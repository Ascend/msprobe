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

"""NaN 最小监控单测共享工具（阶段 B：纯主机、CPU 张量、无 NPU/Megatron）。"""

import os
import time

import torch

from msprobe.pytorch.megatron_nan_monitor import megatron_nan as mn

TOPO_MID = {  # PP 中段 rank（全点位）
    "rank": 5, "world_size": 8, "local_rank": 1, "node_id": "nodeA",
    "dp_rank": 1, "pp_rank": 1, "tp_rank": 0, "cp_rank": 0,
    "pp_size": 4, "vpp": 1,
}
TOPO_FIRST = {  # 物理首 rank（无 pp_input；无 VPP）
    "rank": 0, "world_size": 8, "local_rank": 0, "node_id": "nodeA",
    "dp_rank": 0, "pp_rank": 0, "tp_rank": 0, "cp_rank": 0,
    "pp_size": 4, "vpp": 1,
}
TOPO_VPP = {  # VPP：同物理 rank 多逻辑 stage
    "rank": 4, "world_size": 8, "local_rank": 0, "node_id": "nodeA",
    "dp_rank": 0, "pp_rank": 1, "tp_rank": 0, "cp_rank": 0,
    "pp_size": 2, "vpp": 2,
}


class FakeRSM:
    """rerun_state_machine 替身：state.name/mode.name。"""

    class _State:
        def __init__(self, name):
            self.name = name

    class _Mode:
        def __init__(self, name):
            self.name = name

    def __init__(self, state_name, mode_name="VALIDATE"):
        self.state = FakeRSM._State(state_name)
        self.mode = FakeRSM._Mode(mode_name)


def make_monitor(tmp_path, topo=TOPO_MID, rsm=None, retain=20, args=None,
                 run_id="ut-run"):
    """构造注入拓扑的 MonitorCore（run_id/env 就绪、pass 判定可注入）。"""
    os.environ["MSPROBE_NAN_RUN_ID"] = run_id
    os.environ["MSPROBE_NAN_RETAIN_STEPS"] = str(retain)
    os.environ["MSPROBE_NAN_OUT_ROOT"] = str(tmp_path)
    os.environ["MSPROBE_NAN_TEXTFILE_DIR"] = str(tmp_path / "textfile")
    monitor = mn.MonitorCore(args, topology=dict(topo))
    if rsm is not None:
        monitor._rsm_get = lambda: rsm
    return monitor


def finite(*shape):
    return torch.randn(*shape) if shape else torch.tensor(3.0)


def nan_tensor(*shape):
    return torch.full(shape or (), float("nan"))


def inf_tensor(*shape):
    return torch.full(shape or (), float("inf"))


def wait_for(predicate, timeout=5.0, interval=0.002):
    """轮询等待后台线程完成（CPU 路径回收为微秒级）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def wait_step_end(monitor, step, timeout=5.0):
    """等待该 step 的 step_end 控制行落盘（FIFO 保证先于它的行已写完）。"""
    return wait_for(
        lambda: (monitor.output.read_rows(step)
                 and monitor.output.read_rows(step)[-1].get("type")
                 == "step_end"),
        timeout=timeout)


def read_prom(monitor):
    with open(monitor.output.prom_path, encoding="utf-8") as handle:
        return handle.read()


def run_pass(monitor, step, microbatch, *, vp_stage=None, inp="finite",
             out="finite", is_last_stage=False, first_stage=None,
             pass_id_rsm=None):
    """一次 forward_step 的最小模拟：input 提交 → output 提交 → pass 结束。

    inp/out: "finite" / "nan" / "inf" / None（None=不提交该侧）。
    """
    if pass_id_rsm is not None:
        monitor._rsm_get = lambda: pass_id_rsm
    tensor_map = {"finite": finite(2), "nan": nan_tensor(2),
                  "inf": inf_tensor(2)}
    monitor.pp_input(None if inp is None else tensor_map[inp],
                     microbatch, vp_stage)
    monitor.pp_output(None if out is None else tensor_map[out],
                      microbatch, vp_stage, is_last_stage)
    monitor.finish_pass()
