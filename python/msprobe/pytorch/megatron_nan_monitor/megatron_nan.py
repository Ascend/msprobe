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

"""Megatron 薄适配层（训练进程内）。

把 Megatron 的原生观测点接到统一异步检查管线（``nan_async``）：

- ``init_from_env()``：pretrain 拓扑就绪后初始化；配置入口只有环境变量。初始化失败 → 明确报错并禁用监控，训练不受影响。
- ``begin_step/end_step``：train_step 进入/退出（步骤归因窗口；窗口外的
  forward 调用（评估等）不产生行）。
- ``pp_input/pp_output``：``schedules.forward_step`` 的边界张量检查
  （接收后/计算前、计算后/发送前）。``vp_stage=None``（非 VPP 1F1B 路径）
  归一为 stage=0。
- ``wrap_native_rejection``：包装原生 loss/gnorm 判定的 ``rejection_func``
  ——原生恰好执行一次 isnan/isinf 设备求值时旁路观测同一张量，不新增
  求值；原生未执行判定（首 step 门闩 / rerun pass / 开关关 / 首次命中后
  短路）时该 pass 自然无行，step_end 补写 native_not_checked。
- ``grad_bucket``：``check_grads`` 的 bucket 序号（行 tensor_slot）。
- ``finish_pass``：train_step 每个 forward-backward pass 结束。

约定：训练线程单线程逐 rank 调用（归因上下文为模块级）；全部入口异常
自守（监控绝不打断训练）；未 ENABLE 时所有入口为无副作用直通；Megatron
导入全部延迟到函数内（无 Megatron 环境可导入本模块做单测）。
"""

import atexit
import os
import platform
import subprocess  # nosec B404
import threading
import time

import torch

from msprobe.pytorch.megatron_nan_monitor.output import RankOutput
from msprobe.pytorch.megatron_nan_monitor.state import (
    CHECK_MISSING,
    NAN_FOUND,
    NAN_UNKNOWN,
    POINT_GNORM,
    POINT_LOSS,
    POINT_PP_INPUT,
    POINT_PP_OUTPUT,
    REASON_RING_OVERFLOW,
    REASON_SUBMIT_ERROR,
    NanState,
)
from msprobe.pytorch.megatron_nan_monitor.nan_async import AsyncCheckPipeline

_ERR_PREFIX = "[msprobe-nan] ERROR:"
_REFRESH_INTERVAL_S = 5.0  # .prom 周期刷新
_RUN_BUDGET = 3  # 同类错误日志上限（计数不受限）

# 原生 loss/gnorm 判定消息前缀（钉死 Megatron 1dcf0dafa 工作树，不匹配不观测）
_LOSS_MSG = ("found NaN in local forward loss calculation", "found Inf in local forward loss calculation")
_GNORM_MSG = ("found NaN in local grad norm for bucket #", "found Inf in local grad norm for bucket #")

# RerunStateMachine.state.name → pass_id；DISABLED 恒 0
_RSM_PASS = {
    "INITIAL_RUN": 0,
    "RERUNNING_IN_PLACE": 1,
    "RERUNNING_FROM_CHECKPOINT": 2,
    "RERUNNING_AGAIN_FROM_CHECKPOINT": 3,
}

_LOG_BUDGET = {}
_monitor = None  # type: MonitorCore
_INIT_PID = None  # 初始化进程 pid：fork 子进程不收尾不发布


def _err(msg):
    print("%s %s" % (_ERR_PREFIX, msg), flush=True)


def _err_budgeted(key, msg):
    left = _LOG_BUDGET.get(key, _RUN_BUDGET)
    if left > 0:
        _LOG_BUDGET[key] = left - 1
        _err(msg)


# ── 公共调用接口（patch 调用点；未 ENABLE 时直通） ─────────────────────
def active():
    """当前 MonitorCore（诊断/测试用；None=未启用）。"""
    return _monitor


def init_from_env(args=None):
    """pretrain 拓扑就绪后调用一次。返回 MonitorCore 或 None（未启用/失败）。"""
    global _monitor, _INIT_PID
    if _monitor is not None:
        return _monitor
    if os.environ.get("MSPROBE_NAN_ENABLE") != "1":
        return None
    try:
        _monitor = MonitorCore(args)
    except _InitError as exc:
        _err("监控初始化失败，本次运行不启用（训练不受影响）: %s" % exc)
        _monitor = None
        return None
    except Exception as exc:  # noqa: BLE001 — 监控初始化绝不打断训练
        # 契约：任何初始化异常（文件系统/线程/依赖等）都禁用监控并继续训练
        _err("监控初始化异常，本次运行不启用（训练不受影响）: %r" % (exc,))
        _monitor = None
        return None
    _INIT_PID = os.getpid()
    atexit.register(close)
    return _monitor


def begin_step(step):
    _call("begin_step", step)


def end_step():
    _call("end_step")


def finish_pass():
    _call("finish_pass")


def pp_input(input_tensor, microbatch=None, vp_stage=None):
    monitor = _monitor
    if monitor is not None:
        _guard(monitor.pp_input, input_tensor, microbatch, vp_stage)


def pp_output(output_tensor, microbatch=None, vp_stage=None, is_last_stage=True):
    monitor = _monitor
    if monitor is not None:
        _guard(monitor.pp_output, output_tensor, microbatch, vp_stage, is_last_stage)


def wrap_native_rejection(func, message):
    """validate_result 内包装 isnan/isinf；监控未启用/不覆盖时原样返回。"""
    monitor = _monitor
    if monitor is None:
        return func
    try:
        return monitor.wrap_native_rejection(func, message)
    except Exception as exc:  # noqa: BLE001 — 原生行为优先
        _err_budgeted("wrap", "wrap_native_rejection 异常（原生判定不受影响）: %r" % (exc,))
        return func


def grad_bucket(index):
    _call("grad_bucket", index)


def close():
    """训练退出（有界排空）；幂等。

    fork 安全：DataLoader worker 等子进程经 atexit 调入此处时
    直接返回——不排空、不发布，防止以 fork 时刻的状态副本覆盖
    父进程的 .prom。
    """
    global _monitor
    monitor = _monitor
    if monitor is None:
        return
    if _INIT_PID is not None and os.getpid() != _INIT_PID:
        return  # fork 子进程：收尾与发布只属于初始化进程
    _monitor = None
    try:
        monitor.close()
    except Exception as exc:  # noqa: BLE001
        _err("close 异常: %r" % (exc,))


def _call(name, *args):
    monitor = _monitor
    if monitor is not None:
        _guard(getattr(monitor, name), *args)


def _guard(func, *args):
    try:
        func(*args)
    except Exception as exc:  # noqa: BLE001 — 监控绝不打断训练
        _err_budgeted("guard", "%s 异常（忽略）: %r" % (getattr(func, "__name__", "?"), exc))


# ── 环境与拓扑 ────────────────────────────────────────────────────────
class _InitError(Exception):
    pass


def _read_env():
    run_id = os.environ.get("MSPROBE_NAN_RUN_ID")
    if not run_id:
        raise _InitError("MSPROBE_NAN_RUN_ID 未设置：拒绝启用（同次协调启动必须统一注入）")
    # N2（security）：RUN_ID 用于路径拼接，白名单校验防路径穿越
    import re

    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise _InitError("MSPROBE_NAN_RUN_ID 含非法字符（仅允许字母/数字/./_/-，拒绝路径穿越）: %r" % run_id)
    # A3：可移植默认（原为开发机路径；部署示例与启动器均显式注入，
    # 默认值仅影响未注入的裸用法）
    out_root = os.environ.get("MSPROBE_NAN_OUT_ROOT", os.path.join(os.path.expanduser("~"), "nan_monitor"))
    textfile_dir = os.environ.get("MSPROBE_NAN_TEXTFILE_DIR", os.path.join(out_root, "textfile"))
    try:
        retain = int(os.environ.get("MSPROBE_NAN_RETAIN_STEPS", "20"))
    except ValueError:
        raise _InitError("MSPROBE_NAN_RETAIN_STEPS 非整数")
    if retain < 1:
        raise _InitError("MSPROBE_NAN_RETAIN_STEPS < 1")
    return run_id, out_root, textfile_dir, retain


def _first_int(module, names):
    for name in names:
        func = getattr(module, name, None)
        if func is None:
            continue
        try:
            return int(func())
        except Exception:  # nosec B112
            continue
    return None


def _gather_topology():
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        raise _InitError("torch.distributed 未初始化（init 必须在 initialize_megatron 之后）")
    try:
        from megatron.core import parallel_state as mpu
    except ImportError as exc:
        raise _InitError("megatron.core.parallel_state 不可导入: %r" % (exc,))
    pp_rank = _first_int(mpu, ("get_pipeline_model_parallel_rank", "get_pipeline_rank"))
    pp_size = _first_int(mpu, ("get_pipeline_model_parallel_world_size", "get_pipeline_world_size"))
    vpp = _first_int(mpu, ("get_virtual_pipeline_model_parallel_world_size",))
    if vpp is None:
        vpp = 1
    return {
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "local_rank": int(os.environ.get("LOCAL_RANK") or 0),
        "node_id": platform.node(),
        "dp_rank": _first_int(mpu, ("get_data_parallel_rank",)),
        "pp_rank": pp_rank,
        "tp_rank": _first_int(mpu, ("get_tensor_model_parallel_rank",)),
        "cp_rank": _first_int(mpu, ("get_context_parallel_rank",)),
        "pp_size": pp_size,
        "vpp": max(vpp, 1),
    }


def _enabled_points(topo, args):
    """本 rank 按拓扑与原生检查开关过滤后的启用点位。"""
    pp_rank = topo["pp_rank"]
    pp_size = topo["pp_size"]
    vpp = topo.get("vpp") or 1
    check = bool(getattr(args, "check_for_nan_in_loss_and_grad", True)) if args is not None else True
    points = []
    if vpp > 1 or pp_rank > 0:
        points.append(POINT_PP_INPUT)
    if vpp > 1 or pp_rank < pp_size - 1:
        points.append(POINT_PP_OUTPUT)
    if pp_rank == pp_size - 1 and check:
        points.append(POINT_LOSS)
    if check:
        points.append(POINT_GNORM)
    return points


def _classify_native(message):
    if message.startswith(_LOSS_MSG):
        return POINT_LOSS
    if message.startswith(_GNORM_MSG):
        return POINT_GNORM
    return None


def _enumerate_leaves(tensor, out=None, prefix=""):
    """边界张量 → [(稳定槽位, 叶张量)]。

    只下钻 list/tuple（VPP 边界结构）；槽位＝容器路径（"0"、"1"、"0.1"…）。
    非张量/非浮点/空叶跳过（不构成应检叶）。
    """
    if out is None:
        out = []
    if tensor is None:
        return out
    if isinstance(tensor, (list, tuple)):
        for index, item in enumerate(tensor):
            _enumerate_leaves(item, out, "%s%s%d" % (prefix, "." if prefix else "", index))
        return out
    if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel() > 0:
        out.append((prefix or "0", tensor))
    return out


class _TrainCtx:
    """训练线程归因上下文（train 单线程假设；step=None 表示窗口外）。"""

    __slots__ = ("step", "microbatch", "stage", "first_stage", "bucket")

    def __init__(self):
        self.step = None
        self.microbatch = None
        self.stage = None
        self.first_stage = False
        self.bucket = None


# ── MonitorCore ───────────────────────────────────────────────────────
class MonitorCore:
    """训练线程上下文与后台回调的唯一接线。"""

    def __init__(self, args=None, topology=None):
        run_id, out_root, textfile_dir, retain = _read_env()
        topo = _gather_topology() if topology is None else dict(topology)
        if topo.get("pp_rank") is None or topo.get("pp_size") is None:
            raise _InitError("无法读取 PP 拓扑（初始化过早或布局不支持）")
        self.run_id = run_id
        self.rank = topo["rank"]
        self.topo = topo
        self.pp_rank = topo["pp_rank"]
        self.vpp = topo.get("vpp") or 1
        self.native_points = tuple(point for point in (POINT_LOSS, POINT_GNORM) if point in _enabled_points(topo, args))
        self.state = NanState(self.native_points)
        identity = {key: topo.get(key) for key in ("node_id", "dp_rank", "pp_rank", "tp_rank", "cp_rank", "world_size")}
        self.output = RankOutput(out_root, run_id, self.rank, identity, retain, textfile_dir)
        self._ctx = _TrainCtx()
        self._rsm_get = None  # 延迟解析的 get_rerun_state_machine
        self._closed = False
        self._close_lock = threading.Lock()
        # 仅后台线程访问（init 先行赋值）
        self._next_refresh = time.time()
        self._immediate_refresh = False
        self._write_meta(args)
        self._banner()
        self.pipeline = AsyncCheckPipeline(self)  # 最后启动（回调就绪）

    # ── 初始化输出 ───────────────────────────────────────────────────
    def _write_meta(self, args):
        meta = {
            "run_id": self.run_id,
            "node_id": self.topo.get("node_id"),
            "rank": self.rank,
            "world_size": self.topo.get("world_size"),
            "dp_rank": self.topo.get("dp_rank"),
            "pp_rank": self.topo.get("pp_rank"),
            "tp_rank": self.topo.get("tp_rank"),
            "cp_rank": self.topo.get("cp_rank"),
            "pp_size": self.topo.get("pp_size"),
            "virtual_pp_size": self.vpp,
            "enabled_points": _enabled_points(self.topo, args),
        }
        self.output.write_meta(meta)
        self.output.publish_prom(self.state, 0)
        if self.topo.get("local_rank", 0) == 0:
            self.output.publish_expected_ranks(self.run_id, self.topo.get("node_id"), self.topo.get("world_size"))

    def _banner(self):
        try:
            import msprobe

            pkg_dir = os.path.dirname(os.path.dirname(msprobe.__file__))
            version = "unknown"
            try:
                from importlib.metadata import version as _version

                version = _version("msprobe")
            except Exception:  # nosec B110
                pass
            commit = "unknown"
            try:
                commit = (
                    subprocess.check_output(  # nosec B603, B607
                        ["git", "-C", pkg_dir, "rev-parse", "--short", "HEAD"], timeout=5, stderr=subprocess.DEVNULL
                    )
                    .decode()
                    .strip()
                )
            except Exception:  # nosec B110
                pass
            source = "%s version=%s commit=%s" % (msprobe.__file__, version, commit)
        except Exception:
            source = "unknown"
        print(
            "[msprobe-nan] monitor enabled: source=%s run_id=%s rank=%d/%d "
            "node=%s dp=%s pp=%s/%s vpp=%d points=%s out=%s textfile=%s"
            % (
                source,
                self.run_id,
                self.rank,
                self.topo.get("world_size"),
                self.topo.get("node_id"),
                self.topo.get("dp_rank"),
                self.pp_rank,
                self.topo.get("pp_size"),
                self.vpp,
                _enabled_points(self.topo, None),
                self.output.rank_dir,
                self.output.prom_path,
            ),
            flush=True,
        )

    # ── 训练线程侧（patch 调用点 → 全部轻量/非阻塞） ─────────────────
    def begin_step(self, step):
        ctx = self._ctx
        ctx.step = step
        ctx.microbatch = None
        ctx.stage = None
        ctx.first_stage = False
        ctx.bucket = None
        if step is None:
            _err_budgeted("nostep", "train_step 未提供 iteration：本 step 检查跳过")

    def end_step(self):
        ctx = self._ctx
        ctx.step = None  # 窗口关闭：后续 forward（评估等）不产流
        ctx.microbatch = None
        ctx.stage = None
        ctx.first_stage = False
        ctx.bucket = None

    def finish_pass(self):
        ctx = self._ctx
        if ctx.step is not None:
            self.pipeline.step_end(ctx.step, self._pass_id())
        ctx.microbatch = None
        ctx.stage = None
        ctx.first_stage = False
        ctx.bucket = None

    def grad_bucket(self, index):
        self._ctx.bucket = index

    def pp_input(self, input_tensor, microbatch=None, vp_stage=None):
        ctx = self._ctx
        stage = vp_stage if vp_stage is not None else 0
        ctx.microbatch = microbatch
        ctx.stage = stage
        # 结构性首逻辑 stage（stage0 且物理首 rank）：无上游输入
        ctx.first_stage = (stage == 0) and (self.pp_rank == 0)
        if ctx.step is None:
            return
        if ctx.first_stage:
            # 首逻辑 stage 无上游 PP 输入（契约/点位表/README 声明一致）；
            # 浮点首输入（多模态/浮点 embedding 等非 PP 流数据）不构成
            # 区间输入端——跳过提交，防止 reason 语义从 first_stage_source(2)
            # 误变为 interval_produced(1)（检视意见 #5）
            return
        leaves = _enumerate_leaves(input_tensor)
        if not leaves:
            return  # 无可检叶（含结构无输入）：输出侧按证据不足处理
        self._submit(leaves, POINT_PP_INPUT, microbatch, stage, ctx.first_stage)

    def pp_output(self, output_tensor, microbatch=None, vp_stage=None, is_last_stage=True):
        ctx = self._ctx
        stage = vp_stage if vp_stage is not None else 0
        first_stage = ctx.first_stage
        # 归因窗口随输出侧关闭（loss 判定发生在 input 与 output 之间）
        ctx.microbatch = None
        ctx.stage = None
        ctx.first_stage = False
        if ctx.step is None or is_last_stage:
            return  # 末逻辑 stage 输出即 loss（loss 点位覆盖）
        leaves = _enumerate_leaves(output_tensor)
        if not leaves:
            return  # 留待 step_end 清扫：证据不足，不伪造行
        self._submit(leaves, POINT_PP_OUTPUT, microbatch, stage, first_stage)

    def wrap_native_rejection(self, func, message):
        if func not in (torch.isnan, torch.isinf):
            return func  # 非本监控覆盖的判定（数值大小等）：原样返回
        point = _classify_native(message)
        if point is None or point not in self.native_points:
            return func

        def _wrapped(result):
            outcome = func(result)  # 原生判定恰好一次（不新增设备求值）
            try:
                self._observe_native(point, result)
            except Exception as exc:  # noqa: BLE001
                _err_budgeted("observe", "原生观测异常（判定不受影响）: %r" % (exc,))
            return outcome

        return _wrapped

    def _observe_native(self, point, result):
        ctx = self._ctx
        if ctx.step is None:
            return  # train_step 窗口外（评估等）：不产流
        if not (torch.is_tensor(result) and result.is_floating_point() and result.numel() > 0):
            return
        if point == POINT_LOSS:
            # N5：loss 的首异 input_state 需正确区分首级（pp_size=1 时
            # first_stage 由 pp_input 设 True 后 pp_output 跳过、loss 恰在
            # 两者之间——不传则默认 False 覆盖首级事实，导致 input_state
            # 记成 2(missing) 而非 3(n/a)、纯 DP 永不产生候选序列）
            self._submit([(None, result)], POINT_LOSS, ctx.microbatch, ctx.stage, first_stage=ctx.first_stage)
        else:
            self._submit([(ctx.bucket, result)], POINT_GNORM, None, None)

    def _submit(self, leaves, point, microbatch, stage, first_stage=False):
        ctx = {
            "step": self._ctx.step,
            "microbatch": microbatch,
            "pass_id": self._pass_id(),
            "stage": stage,
            "point": point,
            "first_stage": first_stage,
            "slots": [slot for slot, _tensor in leaves],
        }
        tensors = [tensor for _slot, tensor in leaves]
        reason = REASON_RING_OVERFLOW
        ok = False
        try:
            ok = self.pipeline.submit(tensors, ctx)
        except Exception as exc:  # noqa: BLE001
            reason = REASON_SUBMIT_ERROR
            _err_budgeted("submit", "提交异常（补写 missing 行）: %r" % (exc,))
        if not ok:
            gap = [(slot, NAN_UNKNOWN, NAN_UNKNOWN, CHECK_MISSING, reason) for slot in ctx["slots"]]
            self.pipeline.submit_resolved(ctx, gap)
            # 连 gap 都入不了队：管线计数 rows_dropped，发布时并入 missing

    def _pass_id(self):
        """RerunStateMachine 实际生命周期 → pass（读取失败=None）。"""
        if self._rsm_get is None:
            try:
                from megatron.core.rerun_state_machine import get_rerun_state_machine

                self._rsm_get = get_rerun_state_machine
            except Exception:
                self._rsm_get = False
        if self._rsm_get is False:
            return None
        try:
            machine = self._rsm_get()
            state = machine.state
            name = getattr(state, "name", None) or str(state)
            if name in _RSM_PASS:
                return _RSM_PASS[name]
            if "DISABLED" == getattr(getattr(machine, "mode", None), "name", ""):
                return 0
            return None
        except Exception:
            return None

    # ── 后台回调（唯一状态/文件拥有者线程；异常不得外抛） ─────────────
    def on_rows(self, ctx, leaf_states):
        rows = self.state.record_batch(ctx, leaf_states)
        step = ctx["step"]
        if not self.output.append_rows(step, rows):
            self.state.bump_output_error("jsonl")
        self.output.observe_step(step)
        if any(NAN_FOUND in (leaf[1], leaf[2]) for leaf in leaf_states):
            self._immediate_refresh = True  # 首异常/候选可能更新

    def on_step_end(self, step, pass_id):
        rows, missing = self.state.step_end(step, pass_id)
        if rows and not self.output.append_rows(step, rows):
            self.state.bump_output_error("jsonl")
        if not self.output.append_step_end(step, pass_id, missing):
            self.state.bump_output_error("jsonl")
        self.output.observe_step(step)

    def on_tick(self):
        now = time.time()
        if self._immediate_refresh or now >= self._next_refresh:
            self._next_refresh = now + _REFRESH_INTERVAL_S
            self._immediate_refresh = False
            extra = self.pipeline.stats().get("rows_dropped", 0)
            self.output.publish_prom(self.state, extra)

    # ── 收尾 ─────────────────────────────────────────────────────────
    def close(self):
        """有界排空 + 收尾发布；幂等。"""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        stats = self.pipeline.close()
        try:
            self.state.finish()
            self.output.publish_prom(self.state, stats.get("rows_dropped", 0))
        except Exception as exc:  # noqa: BLE001
            _err("收尾发布异常: %r" % (exc,))
