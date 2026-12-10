# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""NaN/Inf 监控最小状态层：检查行、同计算区间配对、首次快照与完整性计数。

职责边界：只做同一计算内的输入/输出配对与本 rank 的有限
证据快照；不做全局传播图、不做任意历史查询、不做根因评分。全部方法仅在
本 rank 的后台回收线程调用（唯一拥有者），训练线程只经异步管线投递。
"""

import time

# ── JSONL 字符串枚举 ────────────────────────────────────────
NAN_OK = "ok"
NAN_FOUND = "found"
NAN_UNKNOWN = "unknown"

CHECK_COMPLETE = "complete"
CHECK_MISSING = "missing"

# reason 固定枚举（不再扩展语义）
REASON_RING_OVERFLOW = "ring_overflow"
REASON_SUBMIT_ERROR = "submit_error"
REASON_DRAIN_TIMEOUT = "drain_timeout"
REASON_NATIVE_NOT_CHECKED = "native_not_checked"

# ── 指标数值枚举 ───────────────────────────────────────────
NAN_METRIC = {NAN_OK: 0, NAN_FOUND: 1, NAN_UNKNOWN: 2}

# 输入组状态（内部聚合 + 指标值 0/1/2/3）
INPUT_FINITE = "finite"  # 0
INPUT_NONFINITE = "nonfinite"  # 1
INPUT_MISSING = "missing"  # 2
INPUT_NOT_APPLICABLE = "not_applicable"  # 3
INPUT_METRIC = {
    INPUT_FINITE: 0,
    INPUT_NONFINITE: 1,
    INPUT_MISSING: 2,
    INPUT_NOT_APPLICABLE: 3,
}

# 候选 reason 数值（1=区间内产生, 2=首阶段输入来源）
CANDIDATE_INTERVAL_PRODUCED = 1
CANDIDATE_FIRST_STAGE_SOURCE = 2

# 检查点位
POINT_PP_INPUT = "pp_input"
POINT_PP_OUTPUT = "pp_output"
POINT_LOSS = "loss"
POINT_GNORM = "gnorm"
# 区间端点：pp_input 注册输入组，pp_output/loss 闭合——末逻辑 stage 无
# pp_output，以 loss 为区间输出端（末级证据必须包含 loss 计算）。
PAIRING_POINTS = (POINT_PP_INPUT, POINT_PP_OUTPUT, POINT_LOSS)


def make_row(ctx, slot, nan, inf, status, reason=None):
    """构造一条检查行（字段与顺序见返回结构；身份静态字段不重复写入行内）。"""
    return {
        "step": ctx["step"],
        "microbatch": ctx["microbatch"],
        "pass_id": ctx["pass_id"],
        "stage": ctx["stage"],
        "point": ctx["point"],
        "tensor_slot": slot,
        "nan": nan,
        "inf": inf,
        "check_status": status,
        "reason": reason,
        "observed_at": round(time.time(), 3),
    }


def _aggregate_states(leaf_states):
    """叶状态列表 → (nan, inf) 聚合：found 优先，其次 unknown，否则 ok。"""
    nan = inf = NAN_OK
    for _slot, n, i, _status, _reason in leaf_states:
        if n == NAN_FOUND:
            nan = NAN_FOUND
        elif n == NAN_UNKNOWN and nan != NAN_FOUND:
            nan = NAN_UNKNOWN
        if i == NAN_FOUND:
            inf = NAN_FOUND
        elif i == NAN_UNKNOWN and inf != NAN_FOUND:
            inf = NAN_UNKNOWN
    return nan, inf


def _input_group_state(leaf_states):
    """输入组聚合：全有限/有异常/证据不足。

    “全部有限”要求全部应检叶 complete 且 ok；任一 found → nonfinite；
    其余（unknown/missing 混 ok）→ missing（证据不足，不判候选）。
    """
    any_found = False
    all_complete_ok = True
    for _slot, nan, inf, status, _reason in leaf_states:
        if status != CHECK_COMPLETE:
            all_complete_ok = False
            continue
        if NAN_FOUND in (nan, inf):
            any_found = True
        elif nan != NAN_OK or inf != NAN_OK:
            all_complete_ok = False
    if any_found:
        return INPUT_NONFINITE
    if all_complete_ok and leaf_states:
        return INPUT_FINITE
    return INPUT_MISSING


class FirstAnomaly:
    """一个 (point, stage) 的首次异常观察快照。"""

    __slots__ = ("step", "microbatch", "pass_id", "nan", "inf", "input_state", "observed_at")

    def __init__(self, step, microbatch, pass_id, nan, inf, input_state, observed_at):
        self.step = step
        self.microbatch = microbatch
        self.pass_id = pass_id
        self.nan = nan
        self.inf = inf
        self.input_state = input_state
        self.observed_at = observed_at


class FirstCandidate:
    """一个 stage 的首次本地区间候选快照（与首次异常观察独立）。"""

    __slots__ = ("step", "microbatch", "pass_id", "reason", "input_state", "nan", "inf", "observed_at")

    def __init__(self, step, microbatch, pass_id, reason, input_state, nan, inf, observed_at):
        self.step = step
        self.microbatch = microbatch
        self.pass_id = pass_id
        self.reason = reason
        self.input_state = input_state
        self.nan = nan
        self.inf = inf
        self.observed_at = observed_at


class NanState:
    """每 rank 的状态与快照唯一拥有者（仅后台回收线程调用）。

    :param native_points: 本 rank 启用的原生观测点位（"loss"/"gnorm"）；
        step_end 据此为该 pass 未执行判定的点位补写 native_not_checked 行。
    """

    def __init__(self, native_points=()):
        self._native_points = tuple(native_points)
        self._native_seen = {}  # (step, pass) -> set(point)
        self._pass_missing = {}  # (step, pass) -> missing 行数（step_end 行 M）
        self._intervals = {}  # (step, mb, pass, stage) -> 输入组状态
        self.first_anomaly = {}  # (point, stage) -> FirstAnomaly
        self.last_checked_step = {}  # (point, stage) -> 最后 complete 检查行的 step
        self.first_candidate = {}  # stage -> FirstCandidate
        self.missing_checks = 0  # 已写出的 missing 行数
        self.output_errors = {"jsonl": 0, "prom": 0}
        self.last_completed_step = None
        self.last_update = None
        self.run_finished = False

    # ── 检查批处理（输入/输出/原生观测共用一条路径） ─────────────────
    def record_batch(self, ctx, leaf_states):
        """记录一批叶检查结果；返回 rows。

        leaf_states: [(tensor_slot, nan, inf, check_status, reason)]，
        同一次提交的全部叶。配对与候选判定只在区间输出侧组（pp_output；
        末逻辑 stage 为 loss）完成时进行；组状态随即释放。
        返回行含 found 时调用方应安排指标
        立即刷新（首异常/候选快照可能更新）。
        """
        point = ctx["point"]
        rows = [make_row(ctx, *leaf) for leaf in leaf_states]
        if any(leaf[3] == CHECK_COMPLETE for leaf in leaf_states):
            ckey = (point, ctx["stage"])
            if ctx["step"] > self.last_checked_step.get(ckey, -1):
                self.last_checked_step[ckey] = ctx["step"]
        batch_missing = sum(1 for leaf in leaf_states if leaf[3] == CHECK_MISSING)
        self.missing_checks += batch_missing
        pass_key = (ctx["step"], ctx["pass_id"])
        self._pass_missing[pass_key] = self._pass_missing.get(pass_key, 0) + batch_missing
        if point in self._native_points:
            self._native_seen.setdefault(pass_key, set()).add(point)
        nan, inf = _aggregate_states(leaf_states)
        found = NAN_FOUND in (nan, inf)
        input_state = None
        if point in PAIRING_POINTS:
            key = (ctx["step"], ctx["microbatch"], ctx["pass_id"], ctx["stage"])
            if point == POINT_PP_INPUT:
                # 重复 key（同 pass 内不应发生）：旧区间无输出即弃 → 证据不足
                self._intervals[key] = _input_group_state(leaf_states)
            else:
                input_state = self._intervals.pop(key, None)
                if found:
                    self._maybe_candidate(ctx, nan, inf, input_state)
                # 未检出异常的输出组：区间证据（输入正常）随组释放丢弃
        if found:
            self._maybe_first_anomaly(ctx, point, nan, inf, input_state)
        self.last_update = time.time()
        return rows

    def _maybe_first_anomaly(self, ctx, point, nan, inf, input_state):
        """最早 step 的该点位异常；同 step 不改写（首到者保留）。"""
        key = (point, ctx["stage"])
        current = self.first_anomaly.get(key)
        step = ctx["step"]
        if current is not None and current.step <= step:
            return
        if point in (POINT_PP_OUTPUT, POINT_LOSS) and input_state is None:
            # 无配对区间（仅区间输出端可至此）：首逻辑 stage＝结构性无上游
            # （n/a）；非首阶段＝输入证据缺失（missing，不判候选）
            input_state = INPUT_NOT_APPLICABLE if ctx.get("first_stage") else INPUT_MISSING
        self.first_anomaly[key] = FirstAnomaly(
            step, ctx["microbatch"], ctx["pass_id"], nan, inf, input_state, time.time()
        )

    def _maybe_candidate(self, ctx, nan, inf, input_state):
        """输出异常时的区间判定（只保留最早 step 的一份）。"""
        stage = ctx["stage"]
        current = self.first_candidate.get(stage)
        step = ctx["step"]
        if current is not None and current.step <= step:
            return
        if input_state == INPUT_FINITE:
            reason = CANDIDATE_INTERVAL_PRODUCED
            snap_input = INPUT_FINITE
        elif input_state is None and ctx.get("first_stage"):
            reason = CANDIDATE_FIRST_STAGE_SOURCE
            snap_input = INPUT_NOT_APPLICABLE
        else:
            # 输入已异常 → 传播；输入缺失/无输入非首级 → 证据不足。
            # 两种都不形成候选（input_state 仅用于异常观察快照）。
            return
        self.first_candidate[stage] = FirstCandidate(
            step, ctx["microbatch"], ctx["pass_id"], reason, snap_input, nan, inf, time.time()
        )

    # ── step/pass 完成与收尾 ─────────────────────────────────────────
    def step_end(self, step, pass_id):
        """一个 pass 完成。返回 (rows, missing)：

        - 清理该 (step, pass) 的遗留区间（无输出 → 证据不足，不形成候选；
          行已如实写出）。FIFO 保证遗留只属于本 pass。
        - 为启用但该 pass 未产生任何行的原生点位补写 missing 行
          （reason=native_not_checked：首 step 门闩 / rerun pass / 开关关）。
        - missing＝该 pass 的 missing 行总数（含补写行），写入控制行。

        更早 step 的簿记一并回收（其 step_end 丢失时防泄漏，窗口随下一
        step 收敛）。
        """
        for key in [k for k in self._intervals if k[0] == step and k[2] == pass_id]:
            del self._intervals[key]
        # 检视意见 #4：更早 step 的悬挂区间一并回收（其 step_end 丢失时
        # 不泄漏；FIFO 下更早 step 的 pass 已不可能再有输出侧到达）
        for stale in [k for k in self._intervals if k[0] < step]:
            del self._intervals[stale]
        pass_key = (step, pass_id)
        gap_ctx = {"step": step, "microbatch": None, "pass_id": pass_id, "stage": None, "point": None}
        rows = []
        for point in self._native_points:
            if point not in self._native_seen.get(pass_key, ()):
                gap_ctx["point"] = point
                rows.append(make_row(gap_ctx, None, NAN_UNKNOWN, NAN_UNKNOWN, CHECK_MISSING, REASON_NATIVE_NOT_CHECKED))
        self.missing_checks += len(rows)
        missing = self._pass_missing.pop(pass_key, 0) + len(rows)
        for stale in [k for k in self._pass_missing if k[0] < step]:
            del self._pass_missing[stale]
        for stale in [k for k in self._native_seen if k[0] < step]:
            del self._native_seen[stale]
        if self.last_completed_step is None or step > self.last_completed_step:
            self.last_completed_step = step
        self.last_update = time.time()
        return rows, missing

    def finish(self):
        self.run_finished = True
        self.last_update = time.time()

    def bump_output_error(self, sink):
        self.output_errors[sink] = self.output_errors.get(sink, 0) + 1

    def pending_intervals(self):
        return len(self._intervals)
