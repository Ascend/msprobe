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

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from torch.utils.hooks import BackwardHook

from msprobe.core.common.megatron_utils import MegatronStepInfo, wrap_megatron_step
from msprobe.core.dump.data_dump.scope import ModuleRangeScope
from msprobe.core.common.runtime import Runtime
from msprobe.pytorch.dump.module_dump.module_processor import (
    ModuleProcessor,
    wrap_megatron_deallocate,
)


def _wrapper_depth(func):
    depth = 0
    while hasattr(func, "__wrapped__"):
        depth += 1
        func = func.__wrapped__
    return depth


class TestGlobalPatchIdempotency(unittest.TestCase):
    def setUp(self):
        self.original_running = Runtime.is_running
        self.original_input_hook = BackwardHook.setup_input_hook
        self.original_output_hook = BackwardHook.setup_output_hook
        self.original_apply = torch.nn.modules._functions.BackwardHookFunction.apply

    def tearDown(self):
        Runtime.is_running = self.original_running
        BackwardHook.setup_input_hook = self.original_input_hook
        BackwardHook.setup_output_hook = self.original_output_hook
        torch.nn.modules._functions.BackwardHookFunction.apply = self.original_apply
        MegatronStepInfo.reset()

    def test_repeated_module_processor_keeps_single_patch_layer(self):
        ModuleProcessor(None)
        apply_func = torch.nn.modules._functions.BackwardHookFunction.apply
        input_depth = _wrapper_depth(BackwardHook.setup_input_hook)
        output_depth = _wrapper_depth(BackwardHook.setup_output_hook)
        apply_depth = _wrapper_depth(apply_func)
        self.assertEqual(input_depth, 1)
        self.assertEqual(output_depth, 1)
        self.assertEqual(apply_depth, 1)

        for _ in range(3):
            ModuleProcessor(None)

        self.assertEqual(_wrapper_depth(BackwardHook.setup_input_hook), input_depth)
        self.assertEqual(_wrapper_depth(BackwardHook.setup_output_hook), output_depth)
        self.assertEqual(_wrapper_depth(torch.nn.modules._functions.BackwardHookFunction.apply), apply_depth)

    def test_refresh_reuses_instance_and_updates_scope(self):
        scope_a = ModuleRangeScope([], [])
        scope_b = ModuleRangeScope([], [])
        processor = ModuleProcessor(scope_a)
        processor.refresh(scope_b)

        self.assertIs(processor.scope, scope_b)
        self.assertEqual(_wrapper_depth(BackwardHook.setup_input_hook), 1)

    def test_service_refresh_reuses_module_processor(self):
        from msprobe.pytorch.dump.pytorch_service import PytorchService

        processor = ModuleProcessor(ModuleRangeScope([], []))
        service = PytorchService.__new__(PytorchService)
        service.config = SimpleNamespace(load_config=None)
        service.data_collector = SimpleNamespace(scope=ModuleRangeScope([], []))
        service.module_processor = processor

        service._refresh_module_processor()

        self.assertIs(service.module_processor, processor)
        self.assertIs(processor.scope, service.data_collector.scope)

    def test_wrap_megatron_step_counts_each_real_call_once(self):

        def forward_step(*args, **kwargs):
            return "forward"

        wrapped_once = wrap_megatron_step(forward_step)
        wrapped_twice = wrap_megatron_step(wrapped_once)
        self.assertIs(wrapped_twice, wrapped_once)

        MegatronStepInfo.forward_micro_step = 0
        wrapped_twice()
        self.assertEqual(MegatronStepInfo.forward_micro_step, 1)

    def test_wrap_megatron_deallocate_is_idempotent(self):
        def deallocate(out, deallocate_pipeline_outputs=False):
            return out

        wrapped = wrap_megatron_deallocate(deallocate)
        self.assertIs(wrap_megatron_deallocate(wrapped), wrapped)
        mock_func = MagicMock()
        self.assertIsNot(wrap_megatron_deallocate(mock_func), mock_func)

    def test_megatron_patch_applied_once(self):
        schedules, restore = self._install_fake_megatron()
        self.addCleanup(restore)

        ModuleProcessor._patch_megatron_methods()
        patched_forward = schedules.forward_step
        patched_deallocate = schedules.deallocate_output_tensor
        ModuleProcessor._patch_megatron_methods()

        self.assertIs(schedules.forward_step, patched_forward)
        self.assertIs(schedules.deallocate_output_tensor, patched_deallocate)

        MegatronStepInfo.forward_micro_step = 0
        schedules.forward_step()
        self.assertEqual(MegatronStepInfo.forward_micro_step, 1)

    @staticmethod
    def _install_fake_megatron():
        schedules = types.ModuleType("megatron.core.pipeline_parallel.schedules")

        def deallocate_output_tensor(out, deallocate_pipeline_outputs=False):
            return out

        def forward_step(*args, **kwargs):
            return "forward"

        def backward_step(*args, **kwargs):
            return "backward"

        schedules.deallocate_output_tensor = deallocate_output_tensor
        schedules.forward_step = forward_step
        schedules.backward_step = backward_step

        megatron = types.ModuleType("megatron")
        megatron.__path__ = []
        core = types.ModuleType("megatron.core")
        core.__path__ = []
        pipeline = types.ModuleType("megatron.core.pipeline_parallel")
        pipeline.__path__ = []
        pipeline.schedules = schedules

        modules = {
            "megatron": megatron,
            "megatron.core": core,
            "megatron.core.pipeline_parallel": pipeline,
            "megatron.core.pipeline_parallel.schedules": schedules,
        }
        previous = {name: sys.modules.get(name) for name in modules}
        sys.modules.update(modules)

        def restore():
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        return schedules, restore


class TestHookRedirectIdempotency(unittest.TestCase):
    def test_redirect_wait_is_idempotent(self):
        from torch._C._distributed_c10d import Work

        from msprobe.pytorch.dump.api_dump import api_register

        original_wait = Work.wait
        self.addCleanup(setattr, Work, "wait", original_wait)
        sync_target = torch.cuda if api_register.is_gpu else torch.npu
        original_synchronize = sync_target.synchronize
        self.addCleanup(setattr, sync_target, "synchronize", original_synchronize)
        # Guard against another test leaking the global patch: otherwise the checks
        # below would pass against an already-wrapped function.
        self.assertFalse(getattr(original_synchronize, "__msprobe_patched__", False))

        api_register.redirect_wait()
        first_wait, first_synchronize = Work.wait, sync_target.synchronize
        api_register.redirect_wait()

        self.assertIs(Work.wait, first_wait)
        self.assertIs(sync_target.synchronize, first_synchronize)
        self.assertTrue(getattr(first_wait, "__msprobe_patched__", False))
        self.assertTrue(getattr(first_synchronize, "__msprobe_patched__", False))

    def test_wrap_jit_script_func_is_idempotent(self):
        from msprobe.pytorch.dump.api_dump.script_wrapper import wrap_jit_script_func

        original_script = torch.jit.script
        self.addCleanup(setattr, torch.jit, "script", original_script)

        wrap_jit_script_func()
        first_script = torch.jit.script
        wrap_jit_script_func()

        self.assertIs(torch.jit.script, first_script)
        self.assertTrue(getattr(first_script, "__msprobe_patched__", False))
