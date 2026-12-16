# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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

import functools
import os
import threading

import torch
import torch.distributed as dist
from torch.utils import _pytree

from msprobe.core.common.const import Const
from msprobe.core.common.file_utils import load_yaml
from msprobe.core.common.runtime import Runtime
from msprobe.core.common.utils import ThreadSafe, is_msprobe_patched
from msprobe.core.dump.api_dump.api_registry import ApiRegistry
from msprobe.core.dump.hook_manager import BaseHookManager
from msprobe.pytorch.common.log import logger
from msprobe.pytorch.common.utils import torch_without_guard_version, is_gpu, torch_device_guard, parameter_adapter
from msprobe.pytorch.dump.function_factory import get_npu_custom_functions
from msprobe.pytorch.dump.api_dump.hook_module import HOOKModule
from msprobe.pytorch.dump.api_dump.utils import dynamic_import_op

try:
    import mindspeed.ops
except ImportError:
    mindspeed_enable = False
else:
    mindspeed_enable = True

torch_version_above_2 = torch.__version__.split('+')[0] > '2.0'

_supported_api_list_path = (os.path.join(os.path.dirname(os.path.realpath(__file__)), Const.SUPPORT_API_FILE_NAME),)
_cuda_func_mapping = {"npu_fusion_attention": "gpu_fusion_attention"}
dist_data_collect_func = {}

_api_types = {
    Const.PT_FRAMEWORK: {
        Const.PT_API_TYPE_FUNCTIONAL: ((torch.nn.functional,), (torch.nn.functional,)),
        Const.PT_API_TYPE_TENSOR: ((torch.Tensor,), (torch.Tensor,)),
        Const.PT_API_TYPE_TORCH: ((torch,), (torch,)),
        Const.PT_API_TYPE_VF: ((torch._C._VariableFunctionsClass,), (torch._VF,)),
        Const.PT_API_TYPE_DIST: ((dist, dist.distributed_c10d), (dist, dist.distributed_c10d)),
    }
}
if not is_gpu:
    import torch_npu

    if torch_without_guard_version:
        _api_types.get(Const.PT_FRAMEWORK).update(
            {
                Const.PT_API_TYPE_NPU: ((torch.ops.npu, torch_npu), (torch_npu, torch.ops.npu)),
            }
        )
    else:
        _api_types.get(Const.PT_FRAMEWORK).update(
            {Const.PT_API_TYPE_NPU: ((torch_npu._C._VariableFunctionsClass,), (torch_npu,))}
        )
        _api_types.get(Const.PT_FRAMEWORK).update(
            {
                Const.PT_API_TYPE_NPU_DIST: (
                    (torch_npu.distributed,),
                    (torch_npu.distributed, torch_npu.distributed.distributed_c10d),
                )
            }
        )
    if mindspeed_enable:
        _api_types.get(Const.PT_FRAMEWORK).update({Const.PT_API_TYPE_MINDSPEED: ((mindspeed.ops,), (mindspeed.ops,))})
        mindspeed_op_list = (load_yaml(_supported_api_list_path[0]) or {}).get(Const.PT_API_TYPE_MINDSPEED) or []
        mindspeed_op_file_list = [op.split(Const.SEP)[0] + Const.PY_SUFFIX for op in mindspeed_op_list]
        dynamic_import_op(mindspeed.ops, mindspeed_op_file_list)

_inner_used_api = {Const.PT_FRAMEWORK + Const.SEP + Const.PT_API_TYPE_TENSOR: (torch.Tensor, "view_as")}


def reset_dist_collect_func():
    dist_data_collect_func.clear()


@parameter_adapter
def tensor_module_forward(module, *args, **kwargs):
    return module.api_func(*args, **kwargs)


def dist_module_forward(module, *args, **kwargs):
    tid, api_calls = threading.get_ident(), BaseHookManager.api_calls
    call = api_calls.get(tid) if BaseHookManager.inner_api_count.get(tid) == 1 else None
    handle = module.api_func(*args, **kwargs)

    def create_async_callback_func(catch_func):
        ancestors = set()

        def snapshot(value):
            if isinstance(value, dist.P2POp):
                copied = object.__new__(type(value))
                copied.__dict__.update(vars(value), tensor=snapshot(value.tensor))
                return copied
            if isinstance(value, torch.Tensor):
                copied = value.detach()
                # Restore the snapshot's gradient flag inside torch.func transforms.
                copied.requires_grad = value.requires_grad
                return copied

            node = _pytree.SUPPORTED_NODES.get(_pytree._get_node_type(value))
            if node is None:
                return value
            node_id = id(value)
            if node_id in ancestors:
                return None
            ancestors.add(node_id)
            try:
                children, context = node.flatten_fn(value)
                return node.unflatten_fn([snapshot(child) for child in children], context)
            finally:
                ancestors.remove(node_id)

        saved_args, saved_kwargs = snapshot((args, kwargs))

        def store_data():
            full_name = call[1] if api_calls is BaseHookManager.api_calls else None
            catch_func(module, full_name, saved_args, saved_kwargs, handle)

        return store_data

    works = handle if isinstance(handle, (list, tuple)) else (handle,)
    if call and works and all(isinstance(work, dist.distributed_c10d.Work) for work in works):
        with ThreadSafe():
            if call[0] is module and api_calls is BaseHookManager.api_calls and Runtime.is_running:
                # Keep output collection deferred even if the snapshot fails.
                api_calls[tid] = (*call[:3], True)
                try:
                    store_func = create_async_callback_func(module.distributed_forward_hook)
                except Exception as exc:
                    logger.warning(f"Skip async output collection for {call[1]}: {exc}")
                    return handle
                group = set(works), store_func
                for work in group[0]:
                    dist_data_collect_func.setdefault(work, []).append(group)
    return handle


def redirect_wait():
    if hasattr(dist, "Work"):
        from torch.distributed import Work
    else:
        from torch._C._distributed_c10d import Work

    def collect(work, future=None):
        result = future.value() if future is not None else None
        with ThreadSafe():
            for pending, store_func in dist_data_collect_func.pop(work, ()):
                pending.remove(work)
                if not pending:
                    store_func()
        return result

    def collect_pending(pending_works):
        # Only collect the works that were already pending before synchronize started;
        # works registered concurrently afterwards may not be covered by this sync.
        for work in pending_works:
            collect(work)

    if not is_msprobe_patched(Work.wait):
        origin_wait, origin_get_future = Work.wait, Work.get_future

        def wrapped_wait(work, *args, **kwargs):
            result = origin_wait(work, *args, **kwargs)
            if result is not False and work in dist_data_collect_func:
                collect(work)
            return result

        def wrapped_get_future(work):
            future = origin_get_future(work)
            return future.then(functools.partial(collect, work)) if work in dist_data_collect_func else future

        wrapped_wait.__msprobe_patched__ = True
        wrapped_get_future.__msprobe_patched__ = True
        Work.wait, Work.get_future = wrapped_wait, wrapped_get_future

    redirect_synchronize(collect_pending)


def redirect_synchronize(collect_pending):
    def wrap_synchronize(module, attr_name):
        origin_synchronize = getattr(module, attr_name, None)
        if origin_synchronize is None or is_msprobe_patched(origin_synchronize):
            return

        def wrapped_synchronize(*args, **kwargs):
            # torch.npu.synchronize()/torch.cuda.synchronize() wait for every task on the
            # device, so outputs pending before this call are ready afterwards. Snapshot
            # first: works registered concurrently after the sync starts are not covered
            # by this sync and must stay pending.
            pending_works = ()
            if dist_data_collect_func:
                tid = threading.get_ident()
                # Skip synchronize calls made inside msprobe's own hooks (e.g. md5
                # calculation); the user-level synchronize will collect the output.
                if not BaseHookManager.inner_switch.get(tid):
                    with ThreadSafe():
                        pending_works = list(dist_data_collect_func)
            result = origin_synchronize(*args, **kwargs)
            if pending_works:
                collect_pending(pending_works)
            return result

        wrapped_synchronize.__msprobe_patched__ = True
        setattr(module, attr_name, wrapped_synchronize)

    if is_gpu:
        wrap_synchronize(torch.cuda, "synchronize")
        return

    npu_module = getattr(torch, "npu", None)
    if npu_module is not None:
        wrap_synchronize(npu_module, "synchronize")
    torch_npu_module = getattr(torch_npu, "npu", None)
    if torch_npu_module is not None and torch_npu_module is not npu_module:
        wrap_synchronize(torch_npu_module, "synchronize")


def npu_module_forward(module, *args, **kwargs):
    if not module.need_hook:
        npu_custom_functions = get_npu_custom_functions()
        if module.api_name not in npu_custom_functions:
            raise KeyError(f'There is not bench function {module.api_name}')
        if module.device == Const.CUDA_LOWERCASE:
            module.api_name = _cuda_func_mapping.get(module.api_name, module.api_name)
        if module.device in [Const.CUDA_LOWERCASE, Const.CPU_LOWERCASE]:
            return npu_custom_functions[module.api_name](*args, **kwargs)
    return module.api_func(*args, **kwargs)


forward_methods = {"Tensor": tensor_module_forward, "Distributed": dist_module_forward, "NPU": npu_module_forward}


class ApiTemplate(HOOKModule):
    def __init__(self, api_name, api_func, prefix, hook_build_func, need_hook=True, device=Const.CPU_LOWERCASE):
        self.api_name = api_name
        self.prefix = prefix
        self.prefix_api_name = prefix + Const.SEP + str(api_name.split(Const.SEP)[-1]) + Const.SEP
        self.need_hook = need_hook
        self.device = device
        self.op_is_distributed = prefix == Const.DIST_API_TYPE_PREFIX
        if self.need_hook:
            super().__init__(hook_build_func)
        self.api_func = api_func

    @torch_device_guard
    def forward(self, *args, **kwargs):
        exec_func = forward_methods.get(self.prefix)
        exec_func = functools.partial(exec_func, self) if exec_func else self.api_func
        try:
            return exec_func(*args, **kwargs)
        except BaseException:
            tid = threading.get_ident()
            if BaseHookManager.inner_api_count.get(tid) and not BaseHookManager.inner_switch[tid]:
                BaseHookManager.inner_api_count[tid] -= 1
            raise


api_register = None


def get_api_register(return_new=False):
    if return_new:
        return ApiRegistry(_api_types, _inner_used_api, _supported_api_list_path, ApiTemplate)

    global api_register
    if api_register is None:
        api_register = ApiRegistry(_api_types, _inner_used_api, _supported_api_list_path, ApiTemplate)
    return api_register
