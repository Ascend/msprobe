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

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import msprobe.pytorch.dump.api_dump.api_register as api_register
from msprobe.core.dump.hook_manager import BaseHookManager
from msprobe.pytorch.dump.api_dump.api_register import (
    tensor_module_forward,
    dist_module_forward,
    npu_module_forward,
    get_api_register,
    ApiTemplate
)


class TestAPIRegister(unittest.TestCase):
    def setUp(self):
        api_register.api_register = None
        # redirect_wait() globally patches the real synchronize; restore it after each
        # test so later tests (and other modules) still see the original function.
        sync_target = torch.cuda if api_register.is_gpu else torch.npu
        original_synchronize = sync_target.synchronize
        self.addCleanup(setattr, sync_target, "synchronize", original_synchronize)

    def test_tensor_module_forward(self):
        mock_module = MagicMock()
        mock_module.api_name = "test_name"
        mock_module.api_func.return_value = "test_result"

        args = (1, 2, 3)
        kwargs = {"key": "value"}
        result = tensor_module_forward(mock_module, *args, **kwargs)

        mock_module.api_func.assert_called_once_with(*args, **kwargs)
        self.assertEqual(result, "test_result")

    def test_basic_dist_module_forward(self):
        mock_module = MagicMock()
        mock_module.api_func.return_value = "test_handle"
        mock_module.api_name = "test_api"

        result = dist_module_forward(mock_module, 1, 2, key="value")
        mock_module.api_func.assert_called_once_with(1, 2, key="value")
        self.assertEqual(result, "test_handle")

    def test_dist_module_forward_with_wrapper_keyword(self):
        handle = MagicMock()

        def all_reduce(tensor, async_op=False):
            return handle if async_op else None

        @wraps(all_reduce)
        def wrapped(*args, placement, **kwargs):
            return all_reduce(*args, **kwargs)

        module = SimpleNamespace(api_name="all_reduce", api_func=wrapped, distributed_forward_hook=MagicMock())
        cases = (
            ((), {"tensor": 1, "async_op": True}, True),
            ((1, True), {}, True),
            ((1,), {"async_op": False}, False),
            ((1,), {}, False),
        )
        tid = threading.get_ident()
        name = "Distributed.all_reduce.0."
        for args, kwargs, expect_async in cases:
            with self.subTest(args=args, kwargs=kwargs), \
                 patch.object(api_register.Runtime, "is_running", True), \
                 patch.object(api_register, "dist_data_collect_func", {}), \
                 patch.object(api_register.dist.distributed_c10d, "Work", type(handle)), \
                 patch.dict(BaseHookManager.inner_api_count, {tid: 1}), \
                 patch.dict(BaseHookManager.api_calls, {tid: (module, name + "forward", name + "backward", False)}):
                result = dist_module_forward(module, *args, placement="layout", **kwargs)
                self.assertIs(result, handle if expect_async else None)
                self.assertEqual(handle in api_register.dist_data_collect_func, expect_async)
                self.assertEqual(BaseHookManager.api_calls[tid][3], expect_async)

    def test_snapshot_failure_preserves_work_and_skips_output_collection(self):
        handle = MagicMock()
        module = SimpleNamespace(api_func=lambda tensor: handle, distributed_forward_hook=MagicMock())
        tid = threading.get_ident()
        call = (module, "Distributed.collective.0.forward", "backward", False)
        with patch.object(api_register.Runtime, "is_running", True), \
                patch.object(api_register, "dist_data_collect_func", {}), \
                patch.object(api_register.dist.distributed_c10d, "Work", type(handle)), \
                patch.dict(BaseHookManager.inner_api_count, {tid: 1}), \
                patch.dict(BaseHookManager.api_calls, {tid: call}), \
                patch.object(torch.Tensor, "detach", side_effect=RuntimeError("snapshot failed")):
            self.assertIs(dist_module_forward(module, torch.ones(1)), handle)
            self.assertEqual(BaseHookManager.api_calls[tid], (*call[:3], True))
            self.assertNotIn(handle, api_register.dist_data_collect_func)

    def test_async_snapshot_preserves_output_under_grad_with_cyclic_metadata(self):
        handle = MagicMock()
        collect = MagicMock()
        module = SimpleNamespace(api_func=lambda *args, **kwargs: handle, distributed_forward_hook=collect)
        metadata = {}
        metadata["self"] = metadata
        tid = threading.get_ident()
        call = (module, "Distributed.collective.0.forward", "backward", False)

        def forward(tensor):
            shared = [tensor]
            self.assertIs(dist_module_forward(module, shared, shared, placement=metadata), handle)
            return tensor.square().sum()

        with patch.object(api_register.Runtime, "is_running", True), \
                patch.object(api_register, "dist_data_collect_func", {}), \
                patch.object(api_register.dist.distributed_c10d, "Work", type(handle)), \
                patch.dict(BaseHookManager.inner_api_count, {tid: 1}), \
                patch.dict(BaseHookManager.api_calls, {tid: call}):
            self.assertEqual(torch.func.grad(forward)(torch.ones(1)).tolist(), [2.0])
            _, collect_after_wait = api_register.dist_data_collect_func[handle][0]
            collect_after_wait()

        _, _, args, kwargs, _ = collect.call_args.args
        self.assertEqual(kwargs["placement"], {"self": None})
        self.assertIs(metadata["self"], metadata)
        self.assertTrue(args[0][0].requires_grad)
        self.assertTrue(args[1][0].requires_grad)

    def test_batch_wait_collects_once_after_successful_waits(self):
        class Work:
            def wait(self, completed=True):
                return completed

            def get_future(self):
                return torch.futures.Future()

        handles = [Work(), Work()]
        tensor = torch.tensor([1.0])
        buffers = [tensor]
        module = SimpleNamespace(api_func=lambda **kwargs: handles, distributed_forward_hook=MagicMock())
        tid = threading.get_ident()
        name = "Distributed.collective.0.forward"
        with patch.object(api_register.Runtime, "is_running", True), \
                 patch.object(api_register.dist.distributed_c10d, "Work", Work), \
                 patch.object(api_register.dist, "Work", Work), \
                 patch.object(api_register, "dist_data_collect_func", {}), \
                 patch.dict(BaseHookManager.inner_api_count, {tid: 1}), \
                 patch.dict(BaseHookManager.api_calls, {tid: (module, name, "backward", False)}):
            api_register.redirect_wait()
            self.assertIs(dist_module_forward(module, buffers=buffers), handles)
            tensor.unsqueeze_(0)
            buffers.clear()
            self.assertIs(handles[0].wait(False), False)
            module.distributed_forward_hook.assert_not_called()
            tensor.fill_(3.0)
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(lambda work: work.wait(), handles)), [True, True])
            self.assertTrue(handles[0].wait())

        module.distributed_forward_hook.assert_called_once()
        _, recorded_name, _, kwargs, recorded_handles = module.distributed_forward_hook.call_args.args
        self.assertEqual(recorded_name, name)
        self.assertEqual(kwargs["buffers"][0].tolist(), [3.0])
        self.assertIs(recorded_handles, handles)
        self.assertEqual(len(handles), 2)

    def test_shared_work_collects_every_registered_call_after_wait_or_future(self):
        class Work:
            def __init__(self):
                self.future = torch.futures.Future()

            def wait(self):
                return True

            def get_future(self):
                return self.future

        shared, other = Work(), Work()
        collect = MagicMock()
        tid = threading.get_ident()
        with patch.object(api_register.Runtime, "is_running", True), \
                patch.object(api_register.dist.distributed_c10d, "Work", Work), \
                patch.object(api_register.dist, "Work", Work), \
                patch.object(api_register, "dist_data_collect_func", {}), \
                patch.dict(BaseHookManager.inner_api_count, {tid: 1}), \
                patch.dict(BaseHookManager.api_calls):
            api_register.redirect_wait()
            for index, result in enumerate((shared, shared, [shared, other, shared])):
                module = SimpleNamespace(api_func=lambda: result, distributed_forward_hook=collect)
                name = f"Distributed.collective.{index}.forward"
                BaseHookManager.api_calls[tid] = (module, name, "backward", False)
                self.assertIs(dist_module_forward(module), result)
            self.assertTrue(shared.wait())
            self.assertEqual(collect.call_count, 2)
            future = other.get_future()
            self.assertEqual(collect.call_count, 2)
            other.future.set_result("completed")
            self.assertEqual(future.wait(), "completed")
            self.assertEqual(collect.call_count, 3)
            self.assertTrue(other.wait())
            self.assertTrue(shared.wait())
            self.assertEqual(collect.call_count, 3)

        self.assertEqual([args.args[1] for args in collect.call_args_list], [
            "Distributed.collective.0.forward",
            "Distributed.collective.1.forward",
            "Distributed.collective.2.forward",
        ])

    def test_synchronize_collects_pending_async_output(self):
        class Work:
            def wait(self):
                return True

            def get_future(self):
                return torch.futures.Future()

        handle = Work()
        collect = MagicMock()
        module = SimpleNamespace(api_func=lambda tensor: handle, distributed_forward_hook=collect)
        tid = threading.get_ident()
        name = "Distributed.all_reduce.0.forward"
        sync_target = torch.cuda if api_register.is_gpu else torch.npu
        original_synchronize = sync_target.synchronize
        self.addCleanup(setattr, sync_target, "synchronize", original_synchronize)
        sync_target.synchronize = MagicMock(return_value=None)
        with patch.object(api_register.Runtime, "is_running", True), \
                patch.object(api_register.dist.distributed_c10d, "Work", Work), \
                patch.object(api_register.dist, "Work", Work), \
                patch.object(api_register, "dist_data_collect_func", {}), \
                patch.dict(BaseHookManager.inner_switch, {}, clear=True), \
                patch.dict(BaseHookManager.inner_api_count, {tid: 1}), \
                patch.dict(BaseHookManager.api_calls, {tid: (module, name, "backward", False)}):
            api_register.redirect_wait()
            self.assertIs(api_register.dist_module_forward(module, torch.ones(1)), handle)
            self.assertIn(handle, api_register.dist_data_collect_func)
            collect.assert_not_called()

            sync_target.synchronize()

            collect.assert_called_once()
            self.assertNotIn(handle, api_register.dist_data_collect_func)
            # An explicit wait after synchronize must not collect the output twice.
            self.assertTrue(handle.wait())
            self.assertEqual(collect.call_count, 1)

    def test_synchronize_does_not_collect_work_registered_during_sync(self):
        class Work:
            def wait(self):
                return True

            def get_future(self):
                return torch.futures.Future()

        handle, late_handle = Work(), Work()
        collect, late_collect = MagicMock(), MagicMock()
        module = SimpleNamespace(api_func=lambda tensor: handle, distributed_forward_hook=collect)
        tid = threading.get_ident()
        name = "Distributed.all_reduce.0.forward"
        sync_target = torch.cuda if api_register.is_gpu else torch.npu
        original_synchronize = sync_target.synchronize
        self.addCleanup(setattr, sync_target, "synchronize", original_synchronize)

        def register_during_sync(*args, **kwargs):
            # Simulate another thread registering an async collective while this
            # synchronize is in flight; that work is not covered by this sync.
            api_register.dist_data_collect_func.setdefault(late_handle, []).append(
                ({late_handle}, late_collect)
            )

        sync_target.synchronize = MagicMock(side_effect=register_during_sync)
        with patch.object(api_register.Runtime, "is_running", True), \
                patch.object(api_register.dist.distributed_c10d, "Work", Work), \
                patch.object(api_register.dist, "Work", Work), \
                patch.object(api_register, "dist_data_collect_func", {}), \
                patch.dict(BaseHookManager.inner_switch, {}, clear=True), \
                patch.dict(BaseHookManager.inner_api_count, {tid: 1}), \
                patch.dict(BaseHookManager.api_calls, {tid: (module, name, "backward", False)}):
            api_register.redirect_wait()
            api_register.dist_module_forward(module, torch.ones(1))
            sync_target.synchronize()

            collect.assert_called_once()
            late_collect.assert_not_called()
            self.assertIn(late_handle, api_register.dist_data_collect_func)

            # The work registered during the sync is still collected by its own wait.
            self.assertTrue(late_handle.wait())
            late_collect.assert_called_once()

    def test_synchronize_inside_msprobe_hook_keeps_output_pending(self):
        class Work:
            def wait(self):
                return True

            def get_future(self):
                return torch.futures.Future()

        handle = Work()
        collect = MagicMock()
        module = SimpleNamespace(api_func=lambda tensor: handle, distributed_forward_hook=collect)
        tid = threading.get_ident()
        name = "Distributed.all_reduce.0.forward"
        sync_target = torch.cuda if api_register.is_gpu else torch.npu
        original_synchronize = sync_target.synchronize
        self.addCleanup(setattr, sync_target, "synchronize", original_synchronize)
        sync_target.synchronize = MagicMock(return_value=None)
        with patch.object(api_register.Runtime, "is_running", True), \
                patch.object(api_register.dist.distributed_c10d, "Work", Work), \
                patch.object(api_register.dist, "Work", Work), \
                patch.object(api_register, "dist_data_collect_func", {}), \
                patch.dict(BaseHookManager.inner_switch, {tid: True}), \
                patch.dict(BaseHookManager.inner_api_count, {tid: 1}), \
                patch.dict(BaseHookManager.api_calls, {tid: (module, name, "backward", False)}):
            api_register.redirect_wait()
            self.assertIs(api_register.dist_module_forward(module, torch.ones(1)), handle)
            sync_target.synchronize()
            collect.assert_not_called()
            self.assertIn(handle, api_register.dist_data_collect_func)

    def test_redirect_synchronize_without_torch_npu_npu_attr(self):
        npu_module = SimpleNamespace(synchronize=MagicMock(return_value=None))
        with patch.object(api_register, "is_gpu", False), \
                patch.object(api_register, "torch", SimpleNamespace(npu=npu_module)), \
                patch.object(api_register, "torch_npu", SimpleNamespace(), create=True):
            api_register.redirect_synchronize(MagicMock())
        self.assertTrue(getattr(npu_module.synchronize, "__msprobe_patched__", False))

    def test_redirect_synchronize_without_torch_npu_attr(self):
        npu_module = SimpleNamespace(synchronize=MagicMock(return_value=None))
        with patch.object(api_register, "is_gpu", False), \
                patch.object(api_register, "torch", SimpleNamespace()), \
                patch.object(api_register, "torch_npu", SimpleNamespace(npu=npu_module), create=True):
            api_register.redirect_synchronize(MagicMock())
        self.assertTrue(getattr(npu_module.synchronize, "__msprobe_patched__", False))

    @patch('msprobe.pytorch.dump.api_dump.api_register.ApiRegistry')
    def test_get_api_register_with_new_obj(self, mock_api_registry):
        get_api_register(return_new=True)
        mock_api_registry.assert_called_once()
        self.assertIsNone(api_register.api_register)

    @patch('msprobe.pytorch.dump.api_dump.api_register.ApiRegistry')
    def test_get_api_register_with_not_new_obj(self, mock_api_registry):
        get_api_register()
        mock_api_registry.assert_called_once()
        self.assertIsNotNone(api_register.api_register)


class TestNpuModuleForward(unittest.TestCase):
    def setUp(self):
        self.npu_custom_functions = {
            "custom_func": MagicMock(return_value="custom_result"),
            "npu_fusion_attention": MagicMock(return_value="nfa_result"),
            "gpu_fusion_attention": MagicMock(return_value="gfa_result")
        }

        self.module = MagicMock()
        self.module.api_func.return_value = "test_result"

    @patch('msprobe.pytorch.dump.api_dump.api_register.get_npu_custom_functions')
    def test_with_hook_enabled(self, mock_get_npu_custom_functions):
        self.module.need_hook = True
        result = npu_module_forward(self.module, 1, 2, key="value")
        self.module.api_func.assert_called_once_with(1, 2, key="value")
        self.assertEqual(result, "test_result")
        mock_get_npu_custom_functions.assert_not_called()

    def test_with_unknown_api(self):
        self.module.need_hook = False
        self.module.api_name = "unknown_func"
        with patch(
            'msprobe.pytorch.dump.api_dump.api_register.get_npu_custom_functions',
            return_value=self.npu_custom_functions,
        ):
            with self.assertRaises(Exception) as context:
                npu_module_forward(self.module, 1, 2, key="value")
        self.assertIn("There is not bench function unknown_func", str(context.exception))

    def test_cuda_device_with_mapping(self):
        self.module.need_hook = False
        self.module.api_name = "npu_fusion_attention"
        self.module.device = 'cuda'

        with patch(
            'msprobe.pytorch.dump.api_dump.api_register.get_npu_custom_functions',
            return_value=self.npu_custom_functions,
        ):
            result = npu_module_forward(self.module, 1, 2, key="value")
        self.npu_custom_functions["gpu_fusion_attention"].assert_called_once_with(1, 2, key="value")
        self.assertEqual(result, "gfa_result")

    def test_cpu_device(self):
        self.module.need_hook = False
        self.module.api_name = "custom_func"
        self.module.device = "cpu"

        with patch(
            'msprobe.pytorch.dump.api_dump.api_register.get_npu_custom_functions',
            return_value=self.npu_custom_functions,
        ):
            result = npu_module_forward(self.module, 1, 2, key="value")
        self.npu_custom_functions["custom_func"].assert_called_once_with(1, 2, key="value")
        self.assertEqual(result, "custom_result")

    def test_unsupported_device(self):
        self.module.need_hook = False
        self.module.api_name = "custom_func"
        self.module.device = "unsupported_device"

        with patch(
            'msprobe.pytorch.dump.api_dump.api_register.get_npu_custom_functions',
            return_value=self.npu_custom_functions,
        ):
            result = npu_module_forward(self.module, 1, 2, key="value")
        self.module.api_func.assert_called_once_with(1, 2, key="value")
        self.assertEqual(result, "test_result")


class TestApiTemplate(unittest.TestCase):
    def setUp(self):
        self.api_name = "Tensor.test_api"
        self.api_func = MagicMock(return_value="test_result")
        self.prefix = "test_prefix"
        self.hook_build_func = MagicMock()
        self.mock_hook_module = MagicMock()

    def test_init(self):
        with patch('msprobe.pytorch.dump.api_dump.api_register.HOOKModule') as mock_hook_module:
            template = ApiTemplate(
                self.api_name,
                self.api_func,
                self.prefix,
                self.hook_build_func,
                need_hook=False
            )

            self.assertEqual(template.api_name, self.api_name)
            self.assertEqual(template.api_func, self.api_func)
            self.assertEqual(template.prefix, self.prefix)
            self.assertEqual(template.prefix_api_name, "test_prefix.test_api.")
            self.assertEqual(template.device, "cpu")
            self.assertFalse(template.op_is_distributed)
            self.assertFalse(template.need_hook)

    def test_init_with_distributed_prefix(self):
        with patch('msprobe.pytorch.dump.api_dump.api_register.HOOKModule'):
            self.prefix = "Distributed"
            template = ApiTemplate(
                self.api_name,
                self.api_func,
                self.prefix,
                self.hook_build_func,
                need_hook=False,
                device="npu"
            )

            self.assertEqual(template.device, "npu")
            self.assertEqual(template.prefix_api_name, "Distributed.test_api.")
            self.assertTrue(template.op_is_distributed)

    def test_init_without_hook(self):
        with patch('msprobe.pytorch.dump.api_dump.api_register.HOOKModule') as mock_hook_module:
            template = ApiTemplate(
                self.api_name,
                self.api_func,
                self.prefix,
                self.hook_build_func,
                need_hook=False,
                device="npu"
            )

            self.assertFalse(template.need_hook)
            self.mock_hook_module.assert_not_called()

    def test_forward_with_prefix_match(self):
        with patch('msprobe.pytorch.dump.api_dump.api_register.HOOKModule'):
            self.prefix = "Tensor"
            template = ApiTemplate(
                self.api_name,
                self.api_func,
                self.prefix,
                self.hook_build_func,
                need_hook=False,
                device="npu"
            )

            result = template.forward("arg1", key="value")

            self.assertEqual(result, "test_result")

    def test_forward_without_prefix_match(self):
        with patch('msprobe.pytorch.dump.api_dump.api_register.HOOKModule'):
            template = ApiTemplate(
                self.api_name,
                self.api_func,
                self.prefix,
                self.hook_build_func,
                need_hook=False,
                device="npu"
            )

            result = template.forward("arg1", key="value")

            self.api_func.assert_called_once_with("arg1", key="value")
            self.assertEqual(result, "test_result")
