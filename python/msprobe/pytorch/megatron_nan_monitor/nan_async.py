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

"""异步检查回收管线（设备标志环 + 后台回收线程）。

机制要点：

- 训练线程 ``submit(tensors, ctx)``：叶张量单遍 ``torch.aminmax``（NaN 经
  min/max 传播可精确判定；±Inf 经 |值|>finfo.max 判定；NaN 掩蔽 Inf →
  inf=unknown）→ 0 维结果写入预分配设备环 fp64 槽位（同流排队，先于该
  张量后续原地修改）→ 环上记录共享完成事件 → 上下文入队返回。零
  ``.item()``、零设备同步、零磁盘 IO，不持有原张量引用。
- 后台线程按提交顺序：等完成事件（非阻塞 query 轮询）→ 环段取回
  (mn, mx) host 值 → 推导每叶 (nan, inf) 状态 → ``on_rows`` 回调 →
  读位推进（未过的槽位不被复写）。
- 有界：环 N 槽预保留（在飞 ≤ N）；队列容量固定；满载不等待——整批丢弃
  并经 ``submit_resolved`` 补写 missing 行（reason=ring_overflow），连
  missing 行都入不了队时计数并入指标。``close`` 有界排空：超时如实标
  drain_timeout，只回收自己创建的线程。
- CPU 张量走已解析路径（值提交时已知）：单测与无 NPU 环境语义一致。
"""

import math
import queue
import threading
import time

import torch

from msprobe.pytorch.megatron_nan_monitor.state import (
    CHECK_COMPLETE,
    CHECK_MISSING,
    NAN_FOUND,
    NAN_OK,
    NAN_UNKNOWN,
    REASON_DRAIN_TIMEOUT,
)

_ERR_PREFIX = "[msprobe-nan] ERROR:"

RING_SLOTS = 4096  # 每设备在飞叶上限（内部常量，不暴露配置）
QUEUE_SIZE = 8192  # FIFO 容量（检查批 + 控制消息总和的上界）
POLL_INTERVAL_S = 0.001
CLOSE_TIMEOUT_S = 10.0
IDLE_TICK_S = 1.0  # 空闲时回调 on_tick 的周期（指标刷新用）


def _err(msg):
    print("%s %s" % (_ERR_PREFIX, msg), flush=True)


def _leaf_state(mn, mx, finfo_max):
    """(mn, mx) → (nan, inf)（单遍语义；NaN 掩蔽 Inf → unknown）。"""
    if math.isnan(mn) or math.isnan(mx):
        return NAN_FOUND, NAN_UNKNOWN
    if mx > finfo_max or mn < -finfo_max:
        return NAN_OK, NAN_FOUND
    return NAN_OK, NAN_OK


class _DeviceRing:
    """单设备预分配标志环（fp64 保证各浮点 dtype 精确可辨）。

    共享完成事件：每次提交的环写之后在张量设备当前流上 record（显式设备
    上下文防错流）；流序保证 query=True ⟹ 该事件之前的环写完成。回收按
    提交顺序处理，等待共享事件对本条目保守正确（分批回收）。
    """

    def __init__(self, device, slots):
        self.device = device
        self.size = slots
        self.mn = torch.zeros(slots, dtype=torch.float64, device=device)
        self.mx = torch.zeros(slots, dtype=torch.float64, device=device)
        self.ev = torch.npu.Event()
        self.write_count = 0
        self.read_count = 0


class _Entry:
    """一次设备侧提交的回收上下文（ctx 提交时固定，不读后续训练状态）。"""

    __slots__ = ("ring", "slot", "count", "ctx")

    def __init__(self, ring, slot, count, ctx):
        self.ring = ring
        self.slot = slot
        self.count = count
        self.ctx = ctx


class _ResolvedEntry:
    """已解析结果（CPU 路径 / 降级补写的 missing 行）。"""

    __slots__ = ("ctx", "leaf_states")

    def __init__(self, ctx, leaf_states):
        self.ctx = ctx
        self.leaf_states = leaf_states


class _StepEnd:
    """step/pass 完成控制消息（FIFO 保证排在已提交结果之后）。"""

    __slots__ = ("step", "pass_id")

    def __init__(self, step, pass_id):
        self.step = step
        self.pass_id = pass_id


class AsyncCheckPipeline:
    """设备检查标志的异步回收管线（每进程一个；后台线程拥有状态回调）。"""

    def __init__(self, handler, ring_slots=RING_SLOTS, close_timeout_s=CLOSE_TIMEOUT_S):
        """
        :param handler: 回调对象（全部在后台线程调用，异常不得外抛）：
            ``on_rows(ctx, leaf_states)``、``on_step_end(step, pass_id)``、
            ``on_tick()``（空闲/批后回调，供指标周期刷新）。
        """
        self._handler = handler
        self._ring_slots = int(ring_slots)
        self._close_timeout_s = float(close_timeout_s)
        self._rings = {}
        self._rings_lock = threading.Lock()
        self._queue = queue.Queue(maxsize=QUEUE_SIZE)
        self._closed = False
        self._drain_deadline = None
        self._stats_lock = threading.Lock()
        self._stats = {
            "submitted": 0,  # 提交成功的检查批次
            "overflow_drops": 0,  # 环满丢弃（missing 行已补写）
            "recovered": 0,  # 已回收批次数
            "drain_missing": 0,  # close 预算内未完成（如实标 missing）
            "rows_dropped": 0,  # 连 missing 行都未入队（并入指标）
            "step_end_dropped": 0,  # 控制消息丢弃
            "background_errors": 0,
        }
        self._thread = threading.Thread(target=self._run, name="msprobe-nan-async", daemon=True)
        self._thread.start()

    # ── 训练线程侧（稳态零同步） ──────────────────────────────────────
    def submit(self, tensors, ctx):
        """提交一组可检叶子张量（调用方已滤除非浮点/空叶）。

        :return: True=已入队；False=环满/入队失败（调用方补写 missing 行）。
        """
        if self._closed:
            return False
        count = len(tensors)
        if count == 0:
            return True
        ctx = dict(ctx)
        ctx["finfo_max"] = [float(torch.finfo(t.dtype).max) for t in tensors]
        if tensors[0].device.type != "npu":
            with torch.no_grad():
                values = [tuple(torch.aminmax(t.detach())) for t in tensors]
            leaf_states = [
                (slot,) + _leaf_state(mn.item(), mx.item(), finfo) + (CHECK_COMPLETE, None)
                for slot, (mn, mx), finfo in zip(ctx["slots"], values, ctx["finfo_max"])
            ]
            self._bump("submitted")
            return self.submit_resolved(ctx, leaf_states)

        ring = self._ring_for(tensors[0].device)
        with self._rings_lock:
            in_flight = ring.write_count - ring.read_count
            if in_flight + count > ring.size:
                self._bump("overflow_drops")
                return False
            slot = ring.write_count % ring.size
            ring.write_count += count
        try:
            with torch.no_grad():
                values = [tuple(torch.aminmax(t.detach())) for t in tensors]
                for index, (mn, mx) in enumerate(values):
                    idx = (slot + index) % ring.size
                    ring.mn[idx] = mn  # 同流设备内拷贝（回收前不复用）
                    ring.mx[idx] = mx
                with torch.npu.device(tensors[0].device):
                    ring.ev.record()
        except Exception:
            with self._rings_lock:
                ring.write_count -= count  # 回滚保留槽位，in_flight 不泄漏
            raise
        try:
            self._queue.put_nowait(_Entry(ring, slot, count, ctx))
        except queue.Full:
            with self._rings_lock:
                ring.write_count -= count
            self._bump("overflow_drops")
            return False
        self._bump("submitted")
        return True

    def submit_resolved(self, ctx, leaf_states):
        """已解析结果入队（CPU 值 / 环满或提交失败的 missing 补写行）。"""
        if self._closed:
            return False
        try:
            self._queue.put_nowait(_ResolvedEntry(dict(ctx), leaf_states))
        except queue.Full:
            self._bump("rows_dropped", len(leaf_states))
            return False
        return True

    def step_end(self, step, pass_id):
        """训练线程通知一个 pass 完成（非阻塞；排在已提交结果之后）。"""
        if self._closed or step is None:
            return
        try:
            self._queue.put_nowait(_StepEnd(step, pass_id))
        except queue.Full:
            self._bump("step_end_dropped")
            _err("step_end 控制消息入队失败（该 pass 完整性标记缺失）")

    def _ring_for(self, device):
        with self._rings_lock:
            ring = self._rings.get(device)
            if ring is None:
                ring = _DeviceRing(device, self._ring_slots)
                self._rings[device] = ring
            return ring

    # ── 后台回收线程 ─────────────────────────────────────────────────
    def _run(self):
        while True:
            try:
                entry = self._queue.get(timeout=IDLE_TICK_S)
            except queue.Empty:
                self._safe_tick()
                continue
            if entry is None:
                self._safe_tick()
                return
            try:
                if isinstance(entry, _StepEnd):
                    self._handler.on_step_end(entry.step, entry.pass_id)
                elif isinstance(entry, _ResolvedEntry):
                    self._handler.on_rows(entry.ctx, entry.leaf_states)
                else:
                    self._process(entry)
                self._safe_tick()
            except Exception as exc:  # noqa: BLE001 — 线程绝不因单条异常死亡
                self._bump("background_errors")
                _err("异步回收异常（跳过该条目，计数可见）: %r" % (exc,))
            finally:
                if isinstance(entry, _Entry):
                    # 读位推进唯一位置（成功/超时/异常均恰好一次）
                    with self._rings_lock:
                        entry.ring.read_count += entry.count

    def _process(self, entry):
        ring, size = entry.ring, entry.ring.size
        while not ring.ev.query():
            if self._drain_deadline is not None and time.monotonic() > self._drain_deadline:
                self._bump("drain_missing")
                ctx = entry.ctx
                leaf_states = [
                    (slot, NAN_UNKNOWN, NAN_UNKNOWN, CHECK_MISSING, REASON_DRAIN_TIMEOUT) for slot in ctx["slots"]
                ]
                self._handler.on_rows(ctx, leaf_states)
                return
            time.sleep(POLL_INTERVAL_S)
        idx0 = entry.slot
        if idx0 + entry.count <= size:
            segments = [(idx0, idx0 + entry.count)]
        else:
            segments = [(idx0, size), (0, idx0 + entry.count - size)]
        values = []
        for start, stop in segments:
            values.extend(zip(ring.mn[start:stop].tolist(), ring.mx[start:stop].tolist()))
        ctx = entry.ctx
        leaf_states = [
            (slot,) + _leaf_state(mn, mx, finfo) + (CHECK_COMPLETE, None)
            for slot, (mn, mx), finfo in zip(ctx["slots"], values, ctx["finfo_max"])
        ]
        self._handler.on_rows(ctx, leaf_states)
        self._bump("recovered")

    def _safe_tick(self):
        try:
            self._handler.on_tick()
        except Exception as exc:  # noqa: BLE001
            self._bump("background_errors")
            _err("on_tick 回调异常: %r" % (exc,))

    # ── 生命周期与观测 ───────────────────────────────────────────────
    def close(self, timeout_s=None):
        """有界收尾：停止接收 → 排空在飞（每事件至多等剩余预算）→ 线程退出。"""
        if self._closed:
            return self.stats()
        self._closed = True
        budget = self._close_timeout_s if timeout_s is None else float(timeout_s)
        self._drain_deadline = time.monotonic() + budget
        try:
            self._queue.put(None, timeout=budget)
        except queue.Full:
            # 检视意见 #2：队列满时剩余条目无法排空，如实计入
            # drain_missing/rows_dropped，避免指标低估丢弃量
            while True:
                try:
                    leftover = self._queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(leftover, _Entry):
                    self._bump("drain_missing")
                    self._bump("rows_dropped", len(leftover.ctx.get("slots", [])))
            _err("close 哨兵入队失败（队列满，剩余条目已计入 missing）")
        self._thread.join(budget + 1.0)
        if self._thread.is_alive():
            _err("异步回收线程在 %.1fs 预算内未退出（daemon 放弃等待，尾部证据可能缺失）" % budget)
        return self.stats()

    def stats(self):
        with self._stats_lock:
            return dict(self._stats)

    def _bump(self, key, by=1):
        with self._stats_lock:
            self._stats[key] += by
