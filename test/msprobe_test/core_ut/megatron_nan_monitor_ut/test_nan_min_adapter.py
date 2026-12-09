# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of the Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""适配层端到端（CPU 张量 → 异步管线 → 状态/输出）。

覆盖环境变量契约、
train_step 窗口与原生判定包装。拓扑/RSM 均注入，无 Megatron 依赖。
"""

import json
import os

import pytest
import torch

import msprobe.pytorch.megatron_nan_monitor.megatron_nan as mn
from test.msprobe_test.core_ut.megatron_nan_monitor_ut.nan_min_util import (
    TOPO_FIRST,
    TOPO_MID,
    TOPO_VPP,
    FakeRSM,
    finite,
    inf_tensor,
    make_monitor,
    nan_tensor,
    read_prom,
    run_pass,
    wait_for,
    wait_step_end,
)


@pytest.fixture(autouse=True)
def _reset_module_state():
    mn._monitor = None
    mn._INIT_PID = None
    mn._LOG_BUDGET.clear()
    yield
    if mn._monitor is not None:
        mn.close()
    mn._monitor = None
    mn._INIT_PID = None
    mn._LOG_BUDGET.clear()


class TestEnvContract:
    """环境入口与失败降级。"""

    def test_disabled_without_enable_flag(self, monkeypatch, tmp_path):
        for name in ("MSPROBE_NAN_ENABLE", "MSPROBE_NAN_RUN_ID"):
            monkeypatch.delenv(name, raising=False)
        assert mn.init_from_env() is None
        # 未启用：全部入口直通，不产生任何文件/线程
        mn.begin_step(0)
        mn.pp_input(torch.randn(2), 0, 0)
        mn.pp_output(torch.randn(2), 0, 0, False)
        mn.finish_pass()
        mn.end_step()
        mn.grad_bucket(0)
        assert mn.wrap_native_rejection(torch.isnan, "x") is torch.isnan
        assert not os.listdir(str(tmp_path))

    def test_missing_run_id_refuses_to_enable(self, monkeypatch):
        monkeypatch.setenv("MSPROBE_NAN_ENABLE", "1")
        monkeypatch.delenv("MSPROBE_NAN_RUN_ID", raising=False)
        assert mn.init_from_env() is None
        assert mn._monitor is None

    def test_bad_retain_steps_refuses(self, monkeypatch):
        monkeypatch.setenv("MSPROBE_NAN_ENABLE", "1")
        monkeypatch.setenv("MSPROBE_NAN_RUN_ID", "r1")
        monkeypatch.setenv("MSPROBE_NAN_RETAIN_STEPS", "zero")
        assert mn.init_from_env() is None

    def test_init_failure_leaves_training_unaffected(self, monkeypatch):
        # 拓扑缺失（如初始化过早）→ 禁用且不抛出
        monkeypatch.setenv("MSPROBE_NAN_ENABLE", "1")
        monkeypatch.setenv("MSPROBE_NAN_RUN_ID", "r1")
        monkeypatch.setattr(mn, "_gather_topology",
                            lambda: (_ for _ in ()).throw(
                                mn._InitError("too early")))
        assert mn.init_from_env() is None
        mn.begin_step(0)   # 直通不抛
        assert mn._monitor is None


class TestMetaAndPoints:
    """meta.enabled_points 按拓扑过滤。"""

    def test_mid_rank_meta(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            meta = json.load(open(os.path.join(monitor.output.rank_dir,
                                               "meta.json")))
            assert meta["enabled_points"] == ["pp_input", "pp_output",
                                              "gnorm"]
            assert meta["pp_rank"] == 1 and meta["pp_size"] == 4
            assert meta["virtual_pp_size"] == 1
        finally:
            monitor.close()

    def test_first_rank_no_pp_input(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_FIRST)
        try:
            meta = json.load(open(os.path.join(monitor.output.rank_dir,
                                               "meta.json")))
            assert "pp_input" not in meta["enabled_points"]
            assert "pp_output" in meta["enabled_points"]
        finally:
            monitor.close()

    def test_last_stage_no_pp_output_loss_enabled(self, tmp_path):
        topo = dict(TOPO_MID, pp_rank=3)   # pp_size=4 → 末 stage
        monitor = make_monitor(tmp_path, topo)
        try:
            meta = json.load(open(os.path.join(monitor.output.rank_dir,
                                               "meta.json")))
            assert "pp_output" not in meta["enabled_points"]
            assert "loss" in meta["enabled_points"]
        finally:
            monitor.close()

    def test_check_flag_off_disables_native_points(self, tmp_path):
        args = type("Args", (), {"check_for_nan_in_loss_and_grad": False})()
        monitor = make_monitor(tmp_path, TOPO_MID, args=args)
        try:
            meta = json.load(open(os.path.join(monitor.output.rank_dir,
                                               "meta.json")))
            assert meta["enabled_points"] == ["pp_input", "pp_output"]
            assert monitor.native_points == ()
        finally:
            monitor.close()

    def test_expected_ranks_only_local_rank0(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)   # local_rank=1
        try:
            assert not os.path.exists(os.path.join(
                monitor.output.textfile_dir, "msprobe_nan_world_size.prom"))
        finally:
            monitor.close()
        monitor = make_monitor(tmp_path, TOPO_FIRST)   # local_rank=0
        try:
            text = open(os.path.join(
                monitor.output.textfile_dir,
                "msprobe_nan_world_size.prom"), encoding="utf-8").read()
            assert 'node_id="nodeA"} 8' in text
        finally:
            monitor.close()


class TestStepWindow:
    """train_step 窗口归因与 vp_stage 归一。"""

    def test_out_of_window_forward_produces_no_rows(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.end_step()   # 窗口外（如评估）：
            monitor.pp_input(torch.randn(2), 0, 0)
            monitor.pp_output(nan_tensor(2), 0, 0, False)
            monitor.finish_pass()
            assert wait_for(lambda: monitor.output.step_files() == []
                            and monitor.state.pending_intervals() == 0)
            assert "first_anomaly" not in read_prom(monitor)
        finally:
            monitor.close()

    def test_none_step_window(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.begin_step(None)
            monitor.pp_input(torch.randn(2), 0, 0)
            monitor.finish_pass()
            assert wait_for(lambda: monitor.output.step_files() == [])
        finally:
            monitor.close()

    def test_vp_stage_none_normalizes_to_stage_zero(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.begin_step(0)
            monitor.pp_input(torch.randn(2), 3, vp_stage=None)
            monitor.pp_output(torch.randn(2), 3, vp_stage=None,
                              is_last_stage=False)
            monitor.finish_pass()
            monitor.end_step()
            assert wait_step_end(monitor, 0)
            rows = monitor.output.read_rows(0)
            pp_rows = [row for row in rows if row.get("point", "").startswith("pp_")]
            assert all(row["stage"] == 0 for row in pp_rows)
        finally:
            monitor.close()


class TestNativeWrapping:
    """原生判定包装：恰好一次求值、消息分类、未覆盖不动。"""

    def test_wrapped_returns_native_outcome_and_observes_once(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            wrapped = monitor.wrap_native_rejection(
                torch.isnan, "found NaN in local grad norm for bucket #3 in "
                "backward pass before data-parallel communication collective")
            monitor.begin_step(1)
            monitor.grad_bucket(3)
            assert bool(wrapped(torch.tensor([float("nan")]))) is True
            assert bool(wrapped(torch.tensor([1.0]))) is False
            monitor.finish_pass()
            monitor.end_step()
            assert wait_step_end(monitor, 1)
            rows = [row for row in monitor.output.read_rows(1)
                    if row.get("point") == "gnorm"]
            assert len(rows) == 2      # 每次原生判定恰一次观测
            assert rows[0]["tensor_slot"] == 3 and rows[0]["nan"] == "found"
            assert rows[1]["nan"] == "ok"
        finally:
            monitor.close()

    def test_loss_observed_with_forward_context(self, tmp_path):
        # loss 判定落在 input 与 output 之间的归因窗口内（末逻辑 stage）
        monitor = make_monitor(tmp_path, dict(TOPO_MID, pp_rank=3))
        try:
            wrapped = monitor.wrap_native_rejection(
                torch.isnan, "found NaN in local forward loss calculation")
            monitor.begin_step(7)
            monitor.pp_input(torch.randn(2), 4, 0)
            wrapped(torch.tensor([float("nan")]))
            monitor.pp_output(torch.tensor(0.5), 4, 0, is_last_stage=True)
            monitor.finish_pass()
            monitor.end_step()
            assert wait_step_end(monitor, 7)
            row = [row for row in monitor.output.read_rows(7)
                   if row.get("point") == "loss"][0]
            assert row["microbatch"] == 4 and row["stage"] == 0
            # 末逻辑 stage：pp_output 无行（loss 覆盖）
            assert not any(row.get("point") == "pp_output"
                           for row in monitor.output.read_rows(7))
        finally:
            monitor.close()

    def test_unmatched_message_and_func_untouched(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            sentinel = lambda value: True  # noqa: E731
            assert monitor.wrap_native_rejection(
                sentinel, "found NaN in local grad norm for bucket #2") \
                is sentinel
            assert monitor.wrap_native_rejection(
                torch.isnan, "some other message") is torch.isnan
        finally:
            monitor.close()

    def test_native_not_checked_synthesized_when_gate_skips(self, tmp_path):
        # 首 step 门闩：原生未判定 → step_end 补写 native_not_checked 行
        # （注入 FakeRSM 固定 pass 语义：不依赖环境里是否恰好可导入
        #   megatron 真模块——容器内有 .pth 路径而 CI 镜像没有）
        monitor = make_monitor(tmp_path, TOPO_MID, rsm=FakeRSM("INITIAL_RUN"))
        try:
            monitor.begin_step(0)
            monitor.pp_input(torch.randn(2), 0, 0)
            monitor.pp_output(torch.randn(2), 0, 0, False)
            monitor.finish_pass()   # 本 pass 无 gnorm 行
            monitor.end_step()
            assert wait_step_end(monitor, 0)
            rows = monitor.output.read_rows(0)
            gap = [row for row in rows if row.get("point") == "gnorm"]
            assert gap == [{"step": 0, "microbatch": None, "pass_id": 0,
                            "stage": None, "point": "gnorm",
                            "tensor_slot": None, "nan": "unknown",
                            "inf": "unknown", "check_status": "missing",
                            "reason": "native_not_checked",
                            "observed_at": gap[0]["observed_at"]}]
            control = rows[-1]
            assert control["type"] == "step_end" and control["missing"] == 1
        finally:
            monitor.close()

    def test_pass_id_from_rsm_state(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID,
                               rsm=FakeRSM("RERUNNING_IN_PLACE"))
        try:
            monitor.begin_step(2)
            monitor.pp_input(torch.randn(2), 0, 0)
            monitor.pp_output(torch.randn(2), 0, 0, False)
            monitor.finish_pass()
            assert wait_step_end(monitor, 2)
            rows = monitor.output.read_rows(2)
            assert all(row["pass_id"] == 1 for row in rows
                       if row.get("type") != "step_end")
            assert rows[-1]["pass_id"] == 1
        finally:
            monitor.close()

    def test_disabled_mode_pass_is_zero(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID,
                               rsm=FakeRSM("NOT_RUNNING_YET", "DISABLED"))
        try:
            assert monitor._pass_id() == 0
        finally:
            monitor.close()

    def test_unknown_rsm_state_pass_is_none(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID,
                               rsm=FakeRSM("SOMETHING_ELSE"))
        try:
            assert monitor._pass_id() is None
        finally:
            monitor.close()


class TestLeafEnumeration:
    """边界张量叶枚举与槽位稳定性（tensor_slot）。"""

    def test_nested_and_non_float_skipped(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.begin_step(0)
            payload = [torch.randn(2), [torch.randn(2), torch.tensor([1, 2])]]
            monitor.pp_input(payload, 0, 0)
            monitor.pp_output([torch.randn(2), torch.randn(2)], 0, 0, False)
            monitor.finish_pass()
            assert wait_step_end(monitor, 0)
            rows = [row for row in monitor.output.read_rows(0)
                    if row.get("point") == "pp_input"]
            assert [row["tensor_slot"] for row in rows] == ["0", "1.0"]
        finally:
            monitor.close()

    def test_none_input_no_rows_but_first_stage_flag_set(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)   # pp_rank=1 → 非首 stage
        try:
            monitor.begin_step(0)
            monitor.pp_input(None, 0, 0)
            monitor.pp_output(nan_tensor(2), 0, 0, False)
            monitor.finish_pass()
            assert wait_step_end(monitor, 0)
            rows = monitor.output.read_rows(0)
            # 非首 stage 且无输入行 → 证据不足：不形成候选
            assert monitor.state.first_candidate == {}
            assert any(row.get("point") == "pp_output" and row["nan"] == "found"
                       for row in rows)
        finally:
            monitor.close()


class TestEndToEndScenarios:
    """场景 1/2/3/4/7/8/9 端到端（真实异步管线 + 文件输出）。"""

    def test_scenario1_all_normal(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            wrapped = monitor.wrap_native_rejection(
                torch.isnan, "found NaN in local grad norm for bucket #0 "
                "in backward pass before data-parallel communication "
                "collective")
            for step in range(2):
                monitor.begin_step(step)
                for mb in range(2):
                    monitor.pp_input(finite(2), mb, 0)
                    monitor.pp_output(finite(2), mb, 0, False)
                monitor.grad_bucket(0)
                wrapped(finite())   # 原生 gnorm 判定正常执行
                monitor.finish_pass()
                monitor.end_step()
            assert wait_step_end(monitor, 1)
            rows = [row for row in monitor.output.read_rows(1)
                    if row.get("point")]
            assert rows and all(row["nan"] == "ok" and row["inf"] == "ok"
                                and row["check_status"] == "complete"
                                for row in rows)
            control = [row for row in monitor.output.read_rows(1)
                       if row.get("type") == "step_end"][0]
            assert control["missing"] == 0
            monitor.close()
            text = read_prom(monitor)
            assert "first_anomaly" not in text and "candidate" not in text
            line = [item for item in text.splitlines() if item.startswith(
                "msprobe_nan_missing_checks_total{")][0]
            assert line.endswith(" 0")
            assert 'msprobe_nan_run_finished{' in text
        finally:
            monitor.close()

    def test_scenario2_candidate_produced_in_interval(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.begin_step(4)
            monitor.pp_input(finite(2), 1, 0)
            monitor.pp_output(nan_tensor(2), 1, 0, False)
            monitor.finish_pass()
            monitor.end_step()
            monitor.close()
            snap = monitor.state.first_candidate[0]
            assert snap.step == 4 and snap.microbatch == 1
            assert snap.reason == 1 and snap.input_state == "finite"
            text = read_prom(monitor)
            assert "msprobe_nan_candidate_step{" in text
            assert 'msprobe_nan_first_anomaly_input_state{' in text
        finally:
            monitor.close()

    def test_scenario2b_last_stage_loss_candidate(self, tmp_path):
        # 末逻辑 stage：无 pp_output，区间 pp_input→loss 闭合
        monitor = make_monitor(tmp_path, dict(TOPO_MID, pp_rank=3))
        try:
            wrapped = monitor.wrap_native_rejection(
                torch.isnan, "found NaN in local forward loss calculation")
            monitor.begin_step(6)
            monitor.pp_input(finite(2), 2, 0)
            wrapped(torch.tensor([float("nan")]))
            monitor.pp_output(torch.tensor(0.5), 2, 0, is_last_stage=True)
            monitor.finish_pass()
            monitor.end_step()
            monitor.close()
            snap = monitor.state.first_candidate[0]
            assert snap.step == 6 and snap.microbatch == 2
            assert snap.reason == 1 and snap.input_state == "finite"
            text = read_prom(monitor)
            assert 'msprobe_nan_candidate_reason{' in text
            # loss 首异同样携带配对输入态（0=finite，渲染含 loss 点位）
            line = [item for item in text.splitlines() if item.startswith(
                "msprobe_nan_first_anomaly_input_state{")][0]
            assert 'point="loss"' in line and line.endswith(" 0")
        finally:
            monitor.close()

    def test_scenario3_propagation_only(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.begin_step(4)
            monitor.pp_input(nan_tensor(2), 1, 0)
            monitor.pp_output(nan_tensor(2), 1, 0, False)
            monitor.finish_pass()
            monitor.end_step()
            monitor.close()
            assert monitor.state.first_candidate == {}
            assert monitor.state.first_anomaly[("pp_output", 0)] \
                .input_state == "nonfinite"
        finally:
            monitor.close()

    def test_scenario4_missing_input_insufficient_evidence(self, tmp_path,
                                                            monkeypatch):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monkeypatch.setattr(monitor.pipeline, "submit",
                                lambda *a, **k: False)
            monitor.begin_step(4)
            monitor.pp_input(finite(2), 1, 0)   # 环满 → 补写 missing 行
            monkeypatch.undo()
            monitor.pp_output(nan_tensor(2), 1, 0, False)
            monitor.finish_pass()
            monitor.end_step()
            monitor.close()
            assert monitor.state.first_candidate == {}
            assert monitor.state.first_anomaly[("pp_output", 0)] \
                .input_state == "missing"
            rows = monitor.output.read_rows(4)
            gap = [row for row in rows if row.get("point") == "pp_input"][0]
            assert gap["check_status"] == "missing"
            assert gap["reason"] == "ring_overflow"
            # pp_input 缺失 + gnorm 未判定补写 = 2
            assert monitor.state.missing_checks == 2
        finally:
            monitor.close()

    def test_scenario5_inf_found_via_aminmax(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.begin_step(4)
            monitor.pp_input(finite(2), 1, 0)
            monitor.pp_output(inf_tensor(2), 1, 0, False)
            monitor.finish_pass()
            monitor.end_step()
            monitor.close()
            snap = monitor.state.first_candidate[0]
            assert snap.nan == "ok" and snap.inf == "found"
            rows = monitor.output.read_rows(4)
            out = [row for row in rows if row.get("point") == "pp_output"][0]
            assert out["inf"] == "found" and out["check_status"] == "complete"
        finally:
            monitor.close()

    def test_scenario7_first_stage_candidate_source(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_FIRST)
        try:
            monitor.begin_step(4)
            # 首逻辑 stage：input 无可检叶（None）→ 结构性无上游
            monitor.pp_input(None, 1, 0)
            monitor.pp_output(nan_tensor(2), 1, 0, False)
            monitor.finish_pass()
            monitor.end_step()
            monitor.close()
            snap = monitor.state.first_candidate[0]
            assert snap.reason == 2 and snap.input_state == "not_applicable"
            text = read_prom(monitor)
            assert "msprobe_nan_candidate_reason{" in text
        finally:
            monitor.close()

    def test_scenario8_two_snapshots_independent(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.begin_step(6)
            run_pass(monitor, 6, 2, inp="nan", out="nan")   # 传播
            run_pass(monitor, 6, 3, inp="finite", out="nan")  # 本地产生
            monitor.end_step()
            monitor.close()
            anomaly = monitor.state.first_anomaly[("pp_output", 0)]
            assert anomaly.microbatch == 2 and anomaly.input_state == \
                "nonfinite"
            assert monitor.state.first_candidate[0].microbatch == 3
        finally:
            monitor.close()

    def test_scenario9_vpp_stages_isolated(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_VPP)   # vpp=2
        try:
            monitor.begin_step(6)
            # stage0 传播（输入已异常）；stage1 本地产生（输入正常）
            monitor.pp_input(nan_tensor(2), 0, vp_stage=0)
            monitor.pp_output(nan_tensor(2), 0, vp_stage=0,
                              is_last_stage=False)
            monitor.pp_input(finite(2), 0, vp_stage=1)
            monitor.pp_output(nan_tensor(2), 0, vp_stage=1,
                              is_last_stage=False)
            monitor.finish_pass()
            monitor.end_step()
            monitor.close()
            assert set(monitor.state.first_candidate) == {1}
            assert monitor.state.first_anomaly[("pp_output", 0)] \
                .input_state == "nonfinite"
            assert monitor.state.first_anomaly[("pp_output", 1)] \
                .input_state == "finite"
        finally:
            monitor.close()

    def test_scenario9_rerun_passes_isolated(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            rsm0 = FakeRSM("INITIAL_RUN")
            rsm1 = FakeRSM("RERUNNING_IN_PLACE")
            monitor.begin_step(8)
            # pass0：输入正常、被打断（无输出）→ 清扫为证据不足
            run_pass(monitor, 8, 0, inp="finite", out=None,
                     pass_id_rsm=rsm0)
            # pass1（rerun）：输入已异常 → 输出异常为传播，不形成候选
            run_pass(monitor, 8, 0, inp="nan", out="nan",
                     pass_id_rsm=rsm1)
            monitor.end_step()
            monitor.close()
            assert monitor.state.first_candidate == {}
            rows = monitor.output.read_rows(8)
            passes = {row["pass_id"] for row in rows
                      if row.get("type") == "step_end"}
            assert passes == {0, 1}
        finally:
            monitor.close()


class TestCloseSemantics:
    """close：幂等、最终发布、模块级入口。"""

    def test_close_idempotent_and_publishes_final(self, tmp_path):
        monitor = make_monitor(tmp_path, TOPO_MID)
        monitor.begin_step(1)
        run_pass(monitor, 1, 0, inp="finite", out="nan")
        monitor.end_step()
        monitor.close()
        monitor.close()   # 幂等
        text = read_prom(monitor)
        assert 'msprobe_nan_run_finished{run_id="ut-run",' \
               'node_id="nodeA",rank="5"} 1' in text
        assert "msprobe_nan_candidate_step{" in text

    def test_module_close_after_init_from_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MSPROBE_NAN_ENABLE", "1")
        monkeypatch.setenv("MSPROBE_NAN_RUN_ID", "mod-run")
        monkeypatch.setenv("MSPROBE_NAN_OUT_ROOT", str(tmp_path))
        monkeypatch.setenv("MSPROBE_NAN_TEXTFILE_DIR", str(tmp_path /
                                                           "textfile"))
        monkeypatch.setattr(mn, "_gather_topology", lambda: dict(TOPO_MID))
        monitor = mn.init_from_env()
        assert monitor is not None and mn.active() is monitor
        mn.begin_step(3)
        mn.pp_input(torch.randn(2), 0, 0)
        mn.pp_output(nan_tensor(2), 0, 0, False)
        mn.finish_pass()
        mn.end_step()
        mn.close()
        assert mn._monitor is None
        assert "msprobe_nan_candidate_step{" in read_prom(monitor)

    def test_in_place_tensor_mutation_observed_at_point_time(self, tmp_path):
        # 场景 C 前置：提交后原地修改不影响已观察值（CPU 路径提交即值拷贝）
        monitor = make_monitor(tmp_path, TOPO_MID)
        try:
            monitor.begin_step(2)
            tensor = torch.tensor([1.0, 2.0])
            monitor.pp_input(tensor, 0, 0)
            tensor.fill_(float("nan"))    # 模拟原地复用
            monitor.pp_output(finite(2), 0, 0, False)
            monitor.finish_pass()
            monitor.end_step()
            assert wait_step_end(monitor, 2)
            rows = [row for row in monitor.output.read_rows(2)
                    if row.get("point") == "pp_input"]
            assert rows[0]["nan"] == "ok"   # 观察的是点位时刻内容
        finally:
            monitor.close()


class TestForkSafety:
    """A1：fork 子进程（DataLoader worker 等 atexit）不得覆盖父进程 .prom。"""

    def test_forked_child_close_is_noop(self, tmp_path):
        if not hasattr(os, "fork"):
            pytest.skip("平台无 os.fork")
        monitor = make_monitor(tmp_path, TOPO_MID)
        mn._monitor = monitor
        mn._INIT_PID = os.getpid()
        prom = monitor.output.prom_path
        with open(prom, "rb") as fh:
            before = fh.read()
        pid = os.fork()
        if pid == 0:                       # 子进程：模拟 atexit 触发的 close
            try:
                mn.close()
            finally:
                os._exit(0)
        os.waitpid(pid, 0)
        with open(prom, "rb") as fh:
            after = fh.read()
        assert after == before             # 子进程未触碰 .prom
        mn.close()                         # 父进程：正常收尾发布终态
        with open(prom, "rb") as fh:
            final = fh.read()
        assert final != before
        assert b"msprobe_nan_run_finished" in final
