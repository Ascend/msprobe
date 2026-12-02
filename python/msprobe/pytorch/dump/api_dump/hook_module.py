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
import threading
from collections import defaultdict

import torch
from torch import nn
import torch.utils.hooks as full_hooks

from msprobe.core.dump.hook_manager import BaseHookManager
from msprobe.pytorch.common.utils import register_forward_pre_hook, is_float8_tensor


class HOOKModule(nn.Module):
    module_count = defaultdict(int)

    def __init__(self, hook_build_func) -> None:
        super().__init__()
        prefix = self.prefix_api_name if hasattr(self, "prefix_api_name") else ""
        op_is_distributed = self.op_is_distributed if hasattr(self, "op_is_distributed") else False
        if callable(hook_build_func):
            hook_set = hook_build_func(prefix)
            register_forward_pre_hook(self, hook_set.forward_pre_hook)
            if op_is_distributed:
                self.distributed_forward_hook = hook_set.distributed_forward_hook

    def __call__(self, *args, **kwargs):
        return self._call_func(*args, **kwargs)

    @staticmethod
    def reset_module_stats():
        HOOKModule.module_count = defaultdict(int)

    @staticmethod
    def add_module_count(name):
        HOOKModule.module_count[name] += 1

    @staticmethod
    def get_module_count(name):
        return HOOKModule.module_count[name]

    def _call_func(self, *args, **kwargs):
        full_backward_hooks, non_full_backward_hooks = [], []
        if len(self._backward_hooks) > 0:
            full_backward_hooks, non_full_backward_hooks = self._get_backward_hooks()
        for hook in self._forward_pre_hooks.values():
            hook(self, args, kwargs)
        bw_hook = None
        if len(full_backward_hooks) > 0:
            bw_hook = full_hooks.BackwardHook(self, full_backward_hooks)
            args = bw_hook.setup_input_hook(args)
        try:
            if torch._C._get_tracing_state():
                result = self._slow_forward(*args, **kwargs)
            else:
                result = self.forward(*args, **kwargs)
        except Exception:
            # If the hooked API raises, the forward hooks below are skipped and
            # the inner_api_count borrowed by forward_pre_hook leaks. Return it
            # so later API collection is not silently disabled, then re-raise.
            tid = threading.get_ident()
            if BaseHookManager.inner_api_count.get(tid, 0) > 0:
                BaseHookManager.inner_api_count[tid] -= 1
            raise
        for hook in self._forward_hooks.values():
            hook_result = hook(self, args, kwargs, result)
            if hook_result is not None:
                result = hook_result
        if bw_hook:
            result = bw_hook.setup_output_hook(result)
        if len(non_full_backward_hooks) > 0:
            var = result
            while not isinstance(var, torch.Tensor):
                if isinstance(var, dict):
                    var = next((v for v in var.values() if isinstance(v, torch.Tensor)))
                elif isinstance(var, (list, tuple)):
                    if var:
                        var = var[0]
                    else:
                        return result
                else:
                    return result

            if is_float8_tensor(var) or not (var.requires_grad and torch.is_grad_enabled()):
                return result

            grad_fn = var.grad_fn
            if grad_fn is not None:
                for hook in non_full_backward_hooks:
                    wrapper = functools.partial(hook, self)
                    functools.update_wrapper(wrapper, hook)
                    grad_fn.register_hook(wrapper)
                self._maybe_warn_non_full_backward_hook(args, result, grad_fn)
        return result
