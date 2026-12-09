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

"""配对决策表与快照语义（状态层判定）。

直接驱动 NanState（无线程），用配对决策表的每组输入/输出组合断言
候选/异常快照结论；焦点是会改变定界结论的行为，不做镜像测试。
"""

from msprobe.pytorch.megatron_nan_monitor.state import (
    CANDIDATE_FIRST_STAGE_SOURCE,
    CANDIDATE_INTERVAL_PRODUCED,
    CHECK_COMPLETE,
    CHECK_MISSING,
    INPUT_FINITE,
    INPUT_MISSING,
    INPUT_NONFINITE,
    INPUT_NOT_APPLICABLE,
    NAN_FOUND,
    INPUT_METRIC,
    NAN_METRIC,
    NAN_OK,
    NAN_UNKNOWN,
    POINT_GNORM,
    POINT_LOSS,
    POINT_PP_INPUT,
    POINT_PP_OUTPUT,
    REASON_NATIVE_NOT_CHECKED,
    NanState,
    make_row,
)


def ctx(step, mb, point, stage=0, pass_id=0, first_stage=False):
    return {"step": step, "microbatch": mb, "pass_id": pass_id,
            "stage": stage, "point": point, "first_stage": first_stage}


def leaf(slot, nan=NAN_OK, inf=NAN_OK, status=CHECK_COMPLETE, reason=None):
    return (slot, nan, inf, status, reason)


class TestPairingDecisionTable:
    """场景 2/3/4：输入组×输出组 → 候选/传播/证据不足。"""

    def test_finite_input_nan_output_forms_candidate(self):
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT), [leaf("0")])
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        snap = state.first_candidate[0]
        assert snap.step == 5 and snap.reason == CANDIDATE_INTERVAL_PRODUCED
        assert snap.input_state == INPUT_FINITE

    def test_nonfinite_input_found_output_is_propagation_not_candidate(self):
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT),
                           [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        assert state.first_candidate == {}
        # 两侧首异常快照仍在（首次观测事实不因非候选而丢弃）
        assert state.first_anomaly[(POINT_PP_INPUT, 0)].step == 5
        assert state.first_anomaly[(POINT_PP_OUTPUT, 0)].input_state == \
            INPUT_NONFINITE

    def test_missing_input_found_output_is_insufficient_evidence(self):
        state = NanState()
        state.record_batch(
            ctx(5, 0, POINT_PP_INPUT),
            [leaf("0", NAN_UNKNOWN, NAN_UNKNOWN, "missing", "ring_overflow")])
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        assert state.first_candidate == {}
        assert state.first_anomaly[(POINT_PP_OUTPUT, 0)].input_state == \
            INPUT_MISSING

    def test_finite_input_finite_output_no_snapshot(self):
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT), [leaf("0")])
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT), [leaf("0")])
        assert state.first_candidate == {} and state.first_anomaly == {}
        assert state.missing_checks == 0


class TestLeafSemantics:
    """场景 5/6：叶状态聚合与“全部有限”的严格性。"""

    def test_nan_found_inf_unknown_complete_is_valid_anomaly(self):
        # NaN 掩蔽 Inf：complete 行即有效异常，不算漏检
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT),
                           [leaf("0", NAN_OK, NAN_OK)])
        state.record_batch(
            ctx(5, 0, POINT_PP_OUTPUT),
            [leaf("0", NAN_FOUND, NAN_UNKNOWN)])
        snap = state.first_candidate[0]
        assert snap.nan == NAN_FOUND and snap.inf == NAN_UNKNOWN
        assert snap.reason == CANDIDATE_INTERVAL_PRODUCED
        assert state.missing_checks == 0

    def test_one_missing_leaf_invalidates_whole_input_group(self):
        # 多输入中一片缺失 → 输入组非“全部有限” → 输出异常不判候选
        state = NanState()
        state.record_batch(
            ctx(5, 0, POINT_PP_INPUT),
            [leaf("0", NAN_OK, NAN_OK),
             leaf("1", NAN_UNKNOWN, NAN_UNKNOWN, "missing", "ring_overflow")])
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        assert state.first_candidate == {}
        assert state.first_anomaly[(POINT_PP_OUTPUT, 0)].input_state == \
            INPUT_MISSING


class TestFirstStage:
    """场景 7：首逻辑 stage 无上游输入 → 候选含输入来源。"""

    def test_first_stage_output_found_candidate_source(self):
        state = NanState()
        # 首阶段：无 pp_input 提交，直接输出异常（first_stage=True）
        state.record_batch(
            ctx(5, 0, POINT_PP_OUTPUT, first_stage=True),
            [leaf("0", NAN_FOUND)])
        snap = state.first_candidate[0]
        assert snap.reason == CANDIDATE_FIRST_STAGE_SOURCE
        assert snap.input_state == INPUT_NOT_APPLICABLE

    def test_non_first_stage_without_input_is_insufficient(self):
        # 非首阶段且输入无行（如提交失败/结构性缺口）：证据不足，非候选
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT, first_stage=False),
                           [leaf("0", NAN_FOUND)])
        assert state.first_candidate == {}


class TestLastStageLoss:
    """末逻辑 stage 无 pp_output：区间以 loss 闭合。"""

    def test_finite_input_loss_found_forms_candidate(self):
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT, stage=1), [leaf("0")])
        state.record_batch(ctx(5, 0, POINT_LOSS, stage=1),
                           [leaf(None, NAN_FOUND)])
        snap = state.first_candidate[1]
        assert snap.reason == CANDIDATE_INTERVAL_PRODUCED
        assert snap.input_state == INPUT_FINITE
        assert state.first_anomaly[(POINT_LOSS, 1)].input_state == \
            INPUT_FINITE

    def test_nonfinite_input_loss_found_is_propagation_not_candidate(self):
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT, stage=1),
                           [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(5, 0, POINT_LOSS, stage=1),
                           [leaf(None, NAN_FOUND)])
        assert state.first_candidate == {}
        assert state.first_anomaly[(POINT_LOSS, 1)].input_state == \
            INPUT_NONFINITE

    def test_loss_found_without_interval_is_insufficient_evidence(self):
        # 末级无输入证据（如提交失败/VPP 中间 chunk 未观测）：证据不足
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_LOSS, stage=1),
                           [leaf(None, NAN_FOUND)])
        assert state.first_candidate == {}
        assert state.first_anomaly[(POINT_LOSS, 1)].input_state == \
            INPUT_MISSING


class TestSnapshotIndependence:
    """场景 8/9：多 microbatch、多 pass、多 stage 的证据隔离。"""

    def test_propagation_and_local_candidate_kept_separately(self):
        # mb2 传播（输入已异常）、mb3 本地产生：两类快照独立保留
        state = NanState()
        state.record_batch(ctx(5, 2, POINT_PP_INPUT), [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(5, 2, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(5, 3, POINT_PP_INPUT), [leaf("0")])
        state.record_batch(ctx(5, 3, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        assert state.first_candidate[0].microbatch == 3
        assert state.first_anomaly[(POINT_PP_OUTPUT, 0)].microbatch == 2
        assert state.first_anomaly[(POINT_PP_OUTPUT, 0)].input_state == \
            INPUT_NONFINITE

    def test_rerun_pass_does_not_cross_pair(self):
        # 同 step 重跑：pass0 的输入不被 pass1 的输出消费
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT, pass_id=0), [leaf("0")])
        # pass0 被打断：无输出 → step_end 清扫为证据不足
        rows, _missing = state.step_end(5, 0)
        assert rows == []
        state.record_batch(ctx(5, 0, POINT_PP_INPUT, pass_id=1),
                           [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT, pass_id=1),
                           [leaf("0", NAN_FOUND)])
        assert state.first_candidate == {}   # pass1 输入已异常 → 传播
        assert state.pending_intervals() == 0

    def test_vpp_stages_do_not_cross_pair(self):
        # 同 rank 多逻辑 stage：stage0 传播、stage1 本地产生，互不串
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT, stage=0),
                           [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT, stage=0),
                           [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(5, 0, POINT_PP_INPUT, stage=1), [leaf("0")])
        state.record_batch(ctx(5, 0, POINT_PP_OUTPUT, stage=1),
                           [leaf("0", NAN_FOUND)])
        assert set(state.first_candidate) == {1}
        assert state.first_candidate[1].reason == CANDIDATE_INTERVAL_PRODUCED
        # pp_input 侧自身异常同样是首次观测事实（含输入侧证据）
        assert set(state.first_anomaly) == {(POINT_PP_INPUT, 0),
                                            (POINT_PP_OUTPUT, 0),
                                            (POINT_PP_OUTPUT, 1)}
        assert state.first_anomaly[(POINT_PP_INPUT, 0)].step == 5

    def test_earlier_step_snapshot_not_overwritten_by_later(self):
        state = NanState()
        state.record_batch(ctx(9, 0, POINT_PP_INPUT), [leaf("0")])
        state.record_batch(ctx(9, 0, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(11, 4, POINT_PP_INPUT), [leaf("0")])
        state.record_batch(ctx(11, 4, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        assert state.first_candidate[0].step == 9
        assert state.first_anomaly[(POINT_PP_OUTPUT, 0)].step == 9

    def test_same_step_first_arrival_kept(self):
        # 同 step 后到的异常不改写首到快照（不降级改写）
        state = NanState()
        state.record_batch(ctx(6, 2, POINT_PP_INPUT), [leaf("0")])
        state.record_batch(ctx(6, 2, POINT_PP_OUTPUT), [leaf("0", NAN_FOUND)])
        state.record_batch(ctx(6, 5, POINT_PP_INPUT), [leaf("0")])
        state.record_batch(ctx(6, 5, POINT_PP_OUTPUT),
                           [leaf("0", NAN_OK, NAN_FOUND)])
        assert state.first_anomaly[(POINT_PP_OUTPUT, 0)].microbatch == 2
        assert state.first_candidate[0].microbatch == 2


class TestStepEnd:
    """step_end：遗留区间清扫、原生未判定补写、missing 计数与防泄漏。"""

    def test_dangling_interval_swept_no_candidate(self):
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_PP_INPUT), [leaf("0")])
        rows, missing = state.step_end(5, 0)
        # 输入行已写出（complete），无输出 → 区间释放，不形成候选
        assert rows == [] and missing == 0
        assert state.pending_intervals() == 0

    def test_native_not_checked_rows_and_missing_count(self):
        state = NanState(native_points=(POINT_LOSS, POINT_GNORM))
        # 该 pass 只有 loss 行，gnorm 未判定 → 补写一条 missing 行
        state.record_batch(ctx(5, 0, POINT_LOSS, stage=1), [leaf(None)])
        rows, missing = state.step_end(5, 0)
        assert rows == [make_row(
            {"step": 5, "microbatch": None, "pass_id": 0, "stage": None,
             "point": POINT_GNORM},
            None, NAN_UNKNOWN, NAN_UNKNOWN, "missing",
            REASON_NATIVE_NOT_CHECKED)]
        assert missing == 1
        assert state.missing_checks == 1

    def test_native_gap_rows_included_in_pass_missing(self):
        state = NanState(native_points=(POINT_LOSS,))
        state.record_batch(
            ctx(5, 0, POINT_PP_OUTPUT),
            [leaf("0", NAN_UNKNOWN, NAN_UNKNOWN, "missing", "ring_overflow")])
        _rows, missing = state.step_end(5, 0)
        assert missing == 2   # pp 输出叶缺失 + loss 未判定补写

    def test_stale_bookkeeping_pruned_by_later_step(self):
        state = NanState(native_points=(POINT_LOSS,))
        state.record_batch(ctx(5, 0, POINT_LOSS), [leaf(None)])
        state.record_batch(ctx(7, 0, POINT_LOSS), [leaf(None)])
        state.step_end(7, 0)   # step5 的簿记一并回收（step_end 丢失场景）
        assert state._pass_missing == {}
        assert state._native_seen == {(7, 0): {POINT_LOSS}}

    def test_last_completed_step_monotonic(self):
        state = NanState()
        state.step_end(5, 0)
        state.step_end(3, 0)
        assert state.last_completed_step == 5


class TestRowContract:
    """行字段（字段名/顺序/枚举）。"""

    def test_make_row_fields(self):
        row = make_row(ctx(1, 2, POINT_PP_INPUT, stage=3), "0.1",
                       NAN_FOUND, NAN_UNKNOWN, "missing", "drain_timeout")
        assert list(row) == ["step", "microbatch", "pass_id", "stage",
                             "point", "tensor_slot", "nan", "inf",
                             "check_status", "reason", "observed_at"]
        assert row["nan"] == "found" and row["inf"] == "unknown"
        assert row["check_status"] == "missing"
        assert row["reason"] == "drain_timeout"

    def test_metric_value_enums(self):
        assert INPUT_METRIC == {"finite": 0, "nonfinite": 1, "missing": 2,
                                "not_applicable": 3}
        assert NAN_METRIC == {"ok": 0, "found": 1, "unknown": 2}


class TestLastCheckedStep:
    """点位最后完整检查 step（“未检查”判定的数据源）：
    complete 行才计、取最大 step；missing/补写行不算。"""

    def test_complete_batch_records_step(self):
        state = NanState()
        state.record_batch(ctx(5, 0, POINT_LOSS), [leaf(None)])
        assert state.last_checked_step == {(POINT_LOSS, 0): 5}

    def test_missing_only_batch_not_recorded(self):
        state = NanState()
        state.record_batch(
            ctx(5, None, POINT_GNORM, stage=None),
            [leaf(None, NAN_UNKNOWN, NAN_UNKNOWN, CHECK_MISSING,
                  REASON_NATIVE_NOT_CHECKED)])
        assert state.last_checked_step == {}

    def test_mixed_leaf_batch_counts_as_checked(self):
        state = NanState()
        state.record_batch(
            ctx(5, None, POINT_GNORM, stage=None),
            [leaf("0"),
             leaf("1", NAN_UNKNOWN, NAN_UNKNOWN, CHECK_MISSING,
                  "ring_overflow")])
        assert state.last_checked_step == {(POINT_GNORM, None): 5}

    def test_step_is_max_not_last_writer(self):
        state = NanState()
        state.record_batch(ctx(7, 0, POINT_LOSS), [leaf(None)])
        state.record_batch(ctx(3, 0, POINT_LOSS), [leaf(None)])   # 迟到旧 step
        assert state.last_checked_step == {(POINT_LOSS, 0): 7}

    def test_native_gap_rows_do_not_record(self):
        state = NanState(native_points=(POINT_LOSS, POINT_GNORM))
        state.step_end(5, 0)   # 两个原生点位全部补写 native_not_checked
        assert state.last_checked_step == {}
