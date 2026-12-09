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

"""异步回收管线的有界性与如实降级。

CPU 张量走已解析路径验证主流程；环满/关闭超时经注入验证其约定：
有明确不完整状态（missing 行 + 计数），不伪造正常。
"""

import queue
import threading
import time

import torch

import msprobe.pytorch.megatron_nan_monitor.nan_async as nan_async
from msprobe.pytorch.megatron_nan_monitor.state import (
    CHECK_COMPLETE,
    CHECK_MISSING,
    NAN_UNKNOWN,
    REASON_DRAIN_TIMEOUT,
)
from test.msprobe_test.core_ut.megatron_nan_monitor_ut.nan_min_util import finite, nan_tensor, wait_for


class Collector:
    """handler 替身：记录回调（可选门闩模拟慢回收）。"""

    def __init__(self, gate=None):
        self.rows = []
        self.step_ends = []
        self.ticks = 0
        self.gate = gate

    def on_rows(self, ctx, leaf_states):
        if self.gate is not None:
            self.gate.wait()
        self.rows.append((ctx, leaf_states))

    def on_step_end(self, step, pass_id):
        if self.gate is not None:
            self.gate.wait()
        self.step_ends.append((step, pass_id))

    def on_tick(self):
        self.ticks += 1


def _ctx(step=0, point="pp_input", slots=("0",)):
    return {"step": step, "microbatch": 0, "pass_id": 0, "stage": 0,
            "point": point, "first_stage": False, "slots": list(slots)}


class TestCpuResolvedPath:
    """CPU 提交 → 值已解析 → on_rows（与 NPU 语义一致的叶状态）。"""

    def test_finite_and_nan_leaf_states(self):
        handler = Collector()
        pipeline = nan_async.AsyncCheckPipeline(handler)
        try:
            assert pipeline.submit([finite(3), nan_tensor(2)],
                                    _ctx(slots=("0", "1")))
            assert wait_for(lambda: len(handler.rows) == 1)
            ctx, leaves = handler.rows[0]
            assert leaves == [
                ("0", "ok", "ok", CHECK_COMPLETE, None),
                ("1", "found", "unknown", CHECK_COMPLETE, None)]
            assert ctx["point"] == "pp_input"
        finally:
            pipeline.close()

    def test_inf_detected_and_nan_masks_inf(self):
        handler = Collector()
        pipeline = nan_async.AsyncCheckPipeline(handler)
        try:
            pipeline.submit([torch.tensor([1e30, float("inf")])], _ctx())
            pipeline.submit([nan_tensor(1)], _ctx())
            assert wait_for(lambda: len(handler.rows) == 2)
            assert handler.rows[0][1][0][2] == "found"   # inf=found
            assert handler.rows[1][1][0][1] == "found"   # nan=found
            assert handler.rows[1][1][0][2] == "unknown"  # nan 掩蔽 inf
        finally:
            pipeline.close()

    def test_submit_resolved_passthrough_order(self):
        # 控制消息 FIFO：排在已提交结果之后
        handler = Collector()
        pipeline = nan_async.AsyncCheckPipeline(handler)
        try:
            pipeline.submit([finite(1)], _ctx(step=8))
            pipeline.submit_resolved(_ctx(step=8), [("0", "found", "unknown",
                                                     CHECK_COMPLETE, None)])
            pipeline.step_end(8, 0)
            assert wait_for(lambda: len(handler.step_ends) == 1)
            assert len(handler.rows) == 2   # 两批行先于 step_end 回收
        finally:
            pipeline.close()


class TestBoundedDegradation:
    """槽满/队列满/关闭超时：不完整状态如实可见。"""

    def test_queue_full_counts_rows_dropped(self):
        gate = threading.Event()
        handler = Collector(gate=gate)
        pipeline = nan_async.AsyncCheckPipeline(handler)
        try:
            # worker 卡在第一条 on_rows（gate 内、行未记录）
            pipeline.submit([finite(1)], _ctx())
            time.sleep(0.2)
            small = queue.Queue(maxsize=1)
            small.put("blocker")
            pipeline._queue = small
            ok = pipeline.submit_resolved(_ctx(step=9), [("0", "found",
                                                          "unknown",
                                                          CHECK_COMPLETE,
                                                          None)])
            assert ok is False
            assert pipeline.stats()["rows_dropped"] == 1
        finally:
            gate.set()
            pipeline.close(timeout_s=1.0)

    def test_drain_deadline_marks_missing_rows(self):
        # close 预算耗尽：未完成的环段如实标 drain_timeout（不伪造结果）
        handler = Collector()
        pipeline = nan_async.AsyncCheckPipeline(handler)
        try:
            class _FakeEvent:
                @staticmethod
                def query():
                    return False    # 永不完成

            class _FakeRing:
                size = 4
                ev = _FakeEvent()

            entry = nan_async._Entry(_FakeRing, 0, 1, _ctx(step=4))
            pipeline._drain_deadline = time.monotonic() - 1.0  # 已超时
            pipeline._process(entry)
            assert handler.rows == [(
                _ctx(step=4),
                [("0", NAN_UNKNOWN, NAN_UNKNOWN, CHECK_MISSING,
                  REASON_DRAIN_TIMEOUT)])]
            assert pipeline.stats()["drain_missing"] == 1
        finally:
            pipeline.close(timeout_s=1.0)

    def test_close_is_bounded_with_stuck_handler(self):
        # 回调卡死：close 在预算内返回，不无限等待
        gate = threading.Event()
        handler = Collector(gate=gate)
        pipeline = nan_async.AsyncCheckPipeline(handler,
                                                close_timeout_s=0.3)
        pipeline.submit([finite(1)], _ctx())       # worker 卡在 on_rows
        time.sleep(0.1)
        start = time.monotonic()
        stats = pipeline.close()                   # 不得抛出/挂死
        elapsed = time.monotonic() - start
        assert elapsed < 2.0
        gate.set()
        assert stats["submitted"] == 1

    def test_submit_after_close_returns_false(self):
        handler = Collector()
        pipeline = nan_async.AsyncCheckPipeline(handler)
        pipeline.close()
        assert pipeline.submit([finite(1)], _ctx()) is False
        assert pipeline.submit_resolved(_ctx(), []) is False

    def test_worker_survives_handler_exception(self):
        class _Boom:
            count = 0

            def on_rows(self, ctx, leaf_states):
                _Boom.count += 1
                raise RuntimeError("boom")

            def on_step_end(self, step, pass_id):
                raise RuntimeError("boom")

            def on_tick(self):
                raise RuntimeError("boom")

        pipeline = nan_async.AsyncCheckPipeline(_Boom())
        try:
            pipeline.submit([finite(1)], _ctx())
            pipeline.step_end(1, 0)
            assert wait_for(lambda: _Boom.count == 1)
            time.sleep(0.05)   # 异常后的后续消息继续处理
            assert pipeline.stats()["background_errors"] >= 2
        finally:
            pipeline.close(timeout_s=1.0)
