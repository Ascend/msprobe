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

"""输出层：滚动窗口、.prom 语义、写入失败如实计数（输出侧）。"""

import json
import os

from msprobe.pytorch.megatron_nan_monitor.output import RankOutput
from msprobe.pytorch.megatron_nan_monitor.state import (
    NAN_FOUND,
    NAN_UNKNOWN,
    POINT_GNORM,
    POINT_PP_INPUT,
    POINT_PP_OUTPUT,
    NanState,
)

IDENT = {"node_id": "nodeA", "dp_rank": 1, "pp_rank": 1, "tp_rank": 0,
         "cp_rank": 0, "world_size": 8}


def _state_with_anomaly(step=3):
    state = NanState()
    state.record_batch(
        {"step": step, "microbatch": 0, "pass_id": 0, "stage": 0,
         "point": POINT_PP_INPUT, "first_stage": False},
        [("0", "ok", "ok", "complete", None)])
    state.record_batch(
        {"step": step, "microbatch": 0, "pass_id": 0, "stage": 0,
         "point": POINT_PP_OUTPUT, "first_stage": False},
        [("0", NAN_FOUND, NAN_UNKNOWN, "complete", None)])
    return state


def make_output(tmp_path, retain=2, rank=1):
    return RankOutput(str(tmp_path), "run-x", rank, IDENT, retain,
                      str(tmp_path / "textfile"))


class TestRollingWindow:
    """场景 10：滚动窗口与首次快照保留。"""

    def test_rolling_deletes_only_completed_old_files(self, tmp_path):
        out = make_output(tmp_path, retain=2)
        for step in range(5):
            out.append_rows(step, [{"step": step}])
            out.append_step_end(step, 0, 0)
            out.observe_step(step)
        assert out.step_files() == [3, 4]

    def test_active_newest_file_never_deleted(self, tmp_path):
        out = make_output(tmp_path, retain=2)
        for step in range(3):
            out.append_rows(step, [{"step": step}])
            out.observe_step(step)
        # step2 仍在写入（无 step_end）：窗口保留 [1,2]
        assert out.step_files() == [1, 2]
        out.append_rows(2, [{"step": 2, "more": True}])
        assert out.read_rows(2) == [{"step": 2}, {"step": 2, "more": True}]

    def test_observe_step_is_monotonic(self, tmp_path):
        out = make_output(tmp_path, retain=2)
        for step in range(4):
            out.append_rows(step, [{"step": step}])
            out.observe_step(step)
        out.observe_step(1)   # 迟到的旧观察不回退窗口
        assert out.step_files() == [2, 3]

    def test_first_snapshot_survives_rolling(self, tmp_path):
        # 首次异常在 step0：原始文件滚动删除后，快照指标仍在
        state = _state_with_anomaly(step=0)
        out = make_output(tmp_path, retain=2)
        for step in range(4):
            out.append_rows(step, [{"step": step}])
            out.observe_step(step)
        out.publish_prom(state, 0)
        text = open(out.prom_path, encoding="utf-8").read()
        assert 'msprobe_nan_first_anomaly_step{run_id="run-x",' \
               'node_id="nodeA",rank="1",point="pp_output",dp="1",pp="1",' \
               'tp="0",cp="0",stage="0"} 0' in text
        assert out.step_files() == [2, 3]   # step0 原始文件已滚动删除


class TestPromSemantics:
    """场景 1：无异常不伪造 first/candidate 序列；integrity 恒在。"""

    def test_normal_state_no_first_series(self, tmp_path):
        out = make_output(tmp_path)
        out.publish_prom(NanState(), 0)
        text = open(out.prom_path, encoding="utf-8").read()
        assert "first_anomaly" not in text and "candidate" not in text
        for name in ("msprobe_nan_missing_checks_total",
                     "msprobe_nan_last_completed_step",
                     "msprobe_nan_last_update_seconds",
                     "msprobe_nan_run_finished"):
            assert name in text

    def test_anomaly_state_renders_families(self, tmp_path):
        out = make_output(tmp_path)
        out.publish_prom(_state_with_anomaly(), 0)
        text = open(out.prom_path, encoding="utf-8").read()
        assert "msprobe_nan_first_anomaly_input_state" in text
        assert "msprobe_nan_candidate_reason" in text
        assert "msprobe_nan_candidate_output_nan" in text

    def test_type_help_consistency_and_no_duplicate_series(self, tmp_path):
        state = _state_with_anomaly()
        state.record_batch(
            {"step": 3, "microbatch": None, "pass_id": 0, "stage": None,
             "point": POINT_GNORM, "first_stage": False},
            [(None, NAN_FOUND, NAN_UNKNOWN, "complete", None)])
        out = make_output(tmp_path)
        out.publish_prom(state, 0)
        text = open(out.prom_path, encoding="utf-8").read()
        seen = {}
        declared = {}
        helped = set()
        for line in text.splitlines():
            if line.startswith("# TYPE "):
                parts = line.split()
                name, metric_type = parts[2], parts[3]
                assert name not in declared, \
                    "duplicate TYPE declaration: %s" % name
                declared[name] = metric_type
                continue
            if line.startswith("# HELP "):
                name = line.split()[2]
                assert name not in helped, \
                    "duplicate HELP declaration: %s" % name
                helped.add(name)
                continue
            if line.startswith("#") or not line:
                continue
            series = line.split("}")[0] + "}"
            assert series not in seen, "duplicate series: %s" % series
            seen[series] = line
            metric = line.split("{")[0]
            assert metric in declared, "undeclared metric %s" % metric
        # 文本格式契约（node_exporter 解析）：TYPE/HELP/数据行三家指标名一致
        assert set(declared) == set(helped), \
            "TYPE/HELP 不成对: %s vs %s" % (sorted(declared), sorted(helped))
        assert set(declared) == {k.split("{")[0] for k in seen}, \
            "声明了但无数据行的指标存在"

    def test_gnorm_has_no_stage_label(self, tmp_path):
        state = NanState()
        state.record_batch(
            {"step": 3, "microbatch": None, "pass_id": 0, "stage": None,
             "point": POINT_GNORM, "first_stage": False},
            [(None, NAN_FOUND, "ok", "complete", None)])
        out = make_output(tmp_path)
        out.publish_prom(state, 0)
        text = open(out.prom_path, encoding="utf-8").read()
        line = [line for line in text.splitlines()
                if line.startswith("msprobe_nan_first_anomaly_step{")][0]
        assert 'point="gnorm"' in line and "stage=" not in line

    def test_mixed_gnorm_and_first_stage_pp_anomaly(self, tmp_path):
        # gnorm（stage=None）与首阶段 pp_output（无配对区间）混排：
        # 排序不崩溃；pp 侧 input_state=n/a(3)；gnorm 无 stage label
        state = NanState()
        state.record_batch(
            {"step": 3, "microbatch": None, "pass_id": 0, "stage": None,
             "point": POINT_GNORM, "first_stage": False},
            [(None, NAN_FOUND, "ok", "complete", None)])
        state.record_batch(
            {"step": 3, "microbatch": 0, "pass_id": 0, "stage": 0,
             "point": POINT_PP_OUTPUT, "first_stage": True},
            [("0", NAN_FOUND, NAN_UNKNOWN, "complete", None)])
        out = make_output(tmp_path)
        out.publish_prom(state, 0)
        text = open(out.prom_path, encoding="utf-8").read()
        gnorm_line = [line for line in text.splitlines()
                      if line.startswith("msprobe_nan_first_anomaly_step{")
                      and 'point="gnorm"' in line][0]
        assert "stage=" not in gnorm_line
        input_line = [line for line in text.splitlines()
                      if line.startswith(
                          "msprobe_nan_first_anomaly_input_state{")][0]
        assert input_line.endswith(" 3")

    def test_label_escaping(self, tmp_path):
        ident = dict(IDENT, node_id='we"ird\\node\n')
        out = RankOutput(str(tmp_path), "run x", 1, ident, 2,
                         str(tmp_path / "textfile"))
        out.publish_prom(NanState(), 0)
        text = open(out.prom_path, encoding="utf-8").read()
        assert 'node_id="we\\"ird\\\\node\\n"' in text

    def test_extra_missing_merged_into_counter(self, tmp_path):
        state = NanState()
        state.missing_checks = 2
        out = make_output(tmp_path)
        out.publish_prom(state, 5)
        text = open(out.prom_path, encoding="utf-8").read()
        line = [line for line in text.splitlines()
                if line.startswith("msprobe_nan_missing_checks_total{")][0]
        assert line.endswith(" 7")

    def test_expected_ranks_written_by_local_rank0(self, tmp_path):
        out = make_output(tmp_path)
        out.publish_expected_ranks("run x", "nodeA", 8)
        text = open(os.path.join(out.textfile_dir,
                                 "msprobe_nan_world_size.prom"),
                    encoding="utf-8").read()
        assert 'msprobe_nan_expected_ranks{run_id="run x",' \
               'node_id="nodeA"} 8' in text


class TestPointLastCheckedFamily:
    """点位最后完整检查 step 族：complete 行才有序列（“未检查”= 无序列）。"""

    def test_checked_points_render_latest_step(self, tmp_path):
        state = _state_with_anomaly()   # pp_input/pp_output 均 complete @step3
        out = make_output(tmp_path)
        out.publish_prom(state, 0)
        text = open(out.prom_path, encoding="utf-8").read()
        assert ('msprobe_nan_point_last_checked_step{run_id="run-x",'
                'node_id="nodeA",rank="1",point="pp_input",dp="1",pp="1",'
                'tp="0",cp="0",stage="0"} 3') in text
        checked = [line for line in text.splitlines()
                   if line.startswith("msprobe_nan_point_last_checked_step{")]
        assert len(checked) == 2   # pp_input + pp_output；gnorm 无 complete 行
        assert all('point="gnorm"' not in line for line in checked)

    def test_gnorm_checked_has_no_stage_label(self, tmp_path):
        state = NanState()
        state.record_batch(
            {"step": 3, "microbatch": None, "pass_id": 0, "stage": None,
             "point": POINT_GNORM, "first_stage": False},
            [(None, "ok", "ok", "complete", None)])
        out = make_output(tmp_path)
        out.publish_prom(state, 0)
        text = open(out.prom_path, encoding="utf-8").read()
        line = [line for line in text.splitlines()
                if line.startswith("msprobe_nan_point_last_checked_step{")][0]
        assert 'point="gnorm"' in line and "stage=" not in line
        assert line.endswith(" 3")

    def test_step_kept_at_max_across_batches(self, tmp_path):
        state = NanState()
        for step in (3, 1, 7):
            state.record_batch(
                {"step": step, "microbatch": 0, "pass_id": 0, "stage": 0,
                 "point": POINT_PP_INPUT, "first_stage": False},
                [("0", "ok", "ok", "complete", None)])
        out = make_output(tmp_path)
        out.publish_prom(state, 0)
        text = open(out.prom_path, encoding="utf-8").read()
        line = [line for line in text.splitlines()
                if line.startswith("msprobe_nan_point_last_checked_step{")][0]
        assert line.endswith(" 7")

    def test_gap_only_state_has_no_series(self, tmp_path):
        # 只有补写的 native_not_checked 行（step_end）：无 complete 行 → 无序列
        state = NanState(native_points=(POINT_GNORM,))
        state.step_end(3, 0)
        out = make_output(tmp_path)
        out.publish_prom(state, 0)
        text = open(out.prom_path, encoding="utf-8").read()
        assert "msprobe_nan_point_last_checked_step" not in text

    def test_normal_state_no_series(self, tmp_path):
        out = make_output(tmp_path)
        out.publish_prom(NanState(), 0)
        text = open(out.prom_path, encoding="utf-8").read()
        assert "msprobe_nan_point_last_checked_step" not in text


class TestWriteFailures:
    """场景 11（输出侧）：写入失败 → 计数可见，不伪造正常。"""

    def test_jsonl_failure_bumps_counter_and_keeps_running(self, tmp_path,
                                                            monkeypatch):
        out = make_output(tmp_path)
        state = _state_with_anomaly()
        real_open = open

        def _broken_open(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if str(path).endswith(".jsonl") and "a" in mode:
                raise OSError("disk full")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr("builtins.open", _broken_open)
        assert out.append_rows(1, [{"step": 1}]) is False
        assert out.read_rows(1) == []
        state.bump_output_error("jsonl")
        out.publish_prom(state, 0)
        text = real_open(out.prom_path, encoding="utf-8").read()
        assert 'msprobe_nan_output_errors_total{run_id="run-x",' \
               'node_id="nodeA",rank="1",sink="jsonl"} 1' in text


class TestJsonlRead:
    """不完整尾行按不完整处理。"""

    def test_incomplete_tail_line_marked(self, tmp_path):
        out = make_output(tmp_path)
        out.append_rows(2, [{"step": 2, "point": "pp_input"}])
        with open(out._step_path(2), "a", encoding="utf-8") as handle:
            handle.write('{"step": 2, "point": ')   # 截断行
        rows = out.read_rows(2)
        assert rows[0] == {"step": 2, "point": "pp_input"}
        assert rows[1] == {"__incomplete__": '{"step": 2, "point":'}

    def test_step_end_control_row_shape(self, tmp_path):
        out = make_output(tmp_path)
        out.append_rows(0, [{"step": 0}])
        out.append_step_end(0, 1, 3)
        rows = out.read_rows(0)
        assert rows == [{"step": 0},
                        {"type": "step_end", "step": 0, "pass_id": 1,
                         "missing": 3}]


class TestMeta:
    """meta.json 原子写与目录创建。"""

    def test_meta_written_atomically(self, tmp_path):
        out = make_output(tmp_path)
        meta = {"run_id": "run-x", "rank": 1,
                "enabled_points": ["pp_output", "loss", "gnorm"]}
        out.write_meta(meta)
        path = os.path.join(out.rank_dir, "meta.json")
        assert json.load(open(path, encoding="utf-8")) == meta
        assert not os.path.exists(path + ".tmp")
        assert os.path.isdir(out.steps_dir)
        assert os.path.isdir(out.textfile_dir)
