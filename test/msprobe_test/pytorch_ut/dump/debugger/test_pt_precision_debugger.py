# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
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

import os
import sys
import tempfile
import unittest
from functools import singledispatch
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import torch

from msprobe.core.common.runtime import Runtime
from msprobe.core.dump.common_config import CommonConfig
from msprobe.core.dump.debugger.precision_debugger import BasePrecisionDebugger
from msprobe.pytorch.common.api_discovery import discover_loaded_custom_apis
from msprobe.pytorch.dump.pytorch_service import PytorchService
from msprobe.pytorch.dump.api_dump import api_register
from msprobe.pytorch.dump.debugger.precision_debugger import PrecisionDebugger
from msprobe.pytorch.dump.pt_config import StatisticsConfig

from msprobe.core.common.const import Const
from msprobe.core.common.exceptions import MsprobeException, FileCheckException
from msprobe.core.common.utils import get_real_step_or_rank


class Args:
    def __init__(self, config_path=None, task=None, dump_path=None, level=None, model=None):
        self.config_path = config_path
        self.task = task
        self.dump_path = dump_path
        self.level = level
        self.model = model


class TestConfiguredApis(unittest.TestCase):
    def setUp(self):
        self.package = ModuleType("msprobe_test_extension")
        modules = patch.dict(sys.modules, {self.package.__name__: self.package})
        modules.start()
        self.addCleanup(modules.stop)
        with patch.object(PytorchService, "_register_api_hook"), patch("msprobe.core.dump.service.build_data_collector"):
            self.service = PytorchService(MagicMock(level=Const.LEVEL_L1, level_ori=Const.LEVEL_L1))

    def register(self, *targets):
        self.service.register_configured_apis(discover_loaded_custom_apis(targets or [self.package.__name__]))

    def test_autograd_export_and_helper_preserve_protocol(self):
        class Scale(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value * 2

            @staticmethod
            def helper(value):
                return value + 1

        module = self.package
        module.Scale, module.scale = Scale, Scale.apply
        module.__all__ = ["Scale", "scale"]
        Scale.__module__ = Scale.forward.__module__ = Scale.helper.__module__ = module.__name__
        self.register(module.__name__, f"{module.__name__}.Scale.helper")
        self.assertNotIn("apply", vars(Scale))
        self.assertIs(Scale.setup_context, torch.autograd.Function.setup_context)
        self.assertFalse(hasattr(Scale.forward, "_msprobe_eager_origin"))
        self.assertTrue(hasattr(module.scale, "_msprobe_eager_origin"))
        self.assertTrue(hasattr(Scale.helper, "_msprobe_eager_origin"))
        torch.testing.assert_close(module.scale(torch.tensor([2.0])), torch.tensor([4.0]))

    def test_inherited_methods_use_defining_class_for_scan_and_subclass_for_explicit_target(self):
        class Parent(torch.nn.Module):
            @classmethod
            def compute(cls, value):
                return cls, value * 2

        class Model(Parent):
            get_extra_state = torch.nn.Module.get_extra_state

        child = self.package.child = ModuleType(f"{self.package.__name__}.child")
        child.Model = Model
        Parent.__module__ = Parent.compute.__func__.__module__ = self.package.__name__
        Model.__module__ = child.__name__
        original = vars(Parent)["compute"]
        self.register(child.__name__)
        self.assertIs(vars(Parent)["compute"], original)
        self.register(child.__name__, self.package.__name__)
        self.assertNotIn("compute", vars(Model))
        self.assertTrue(hasattr(Parent.compute, "_msprobe_eager_origin"))
        self.assertEqual(Model().compute(2), (Model, 4))
        self.assertIs(Model.get_extra_state, torch.nn.Module.get_extra_state)
        self.assertEqual(Model().state_dict(), {})
        with self.assertRaisesRegex(ValueError, "get_extra_state"):
            self.register(f"{child.__name__}.Model.get_extra_state")
        self.service.restore_custom_api(Parent, "compute")
        self.assertIs(vars(Parent)["compute"], original)

        path = f"{child.__name__}.Model.get_submodule"
        inherited = torch.nn.Module.get_submodule
        self.assertNotIn("get_submodule", vars(Model))
        with patch.object(Runtime, "is_running", True), patch.object(self.service, "build_hook") as hook:
            self.register(path)
            model = Model()
            self.assertIs(model.get_submodule(""), model)
            hook.assert_called_once_with(Const.API, f"{path}.")
        self.assertIs(torch.nn.Module.get_submodule, inherited)
        self.service.restore_custom_api(Model, "get_submodule")
        self.assertNotIn("get_submodule", vars(Model))

    def test_loaded_discovery_leaves_imports_and_lazy_exports_alone(self):
        package = self.package
        package.__all__ = ("worker", "lazy")
        package.__getattr__ = MagicMock(side_effect=AssertionError("unexpected lazy export"))
        exec("def worker(value): return value * 2", vars(package))
        child = package.native = ModuleType(f"{package.__name__}.native")
        exec("def run(value): return value + 1", vars(child))
        with tempfile.TemporaryDirectory() as directory:
            package.__path__ = [directory]
            (Path(directory) / "adapter.py").write_text(f"import {package.__name__}.worker\n", encoding="utf-8")
            (Path(directory) / "worker.py").touch()
            bindings = discover_loaded_custom_apis([package.__name__])
            self.assertNotIn(f"{package.__name__}.adapter", sys.modules)
            self.assertNotIn(f"{package.__name__}.worker", sys.modules)
            with self.assertRaisesRegex(ValueError, "loaded modules"):
                discover_loaded_custom_apis([f"{package.__name__}.adapter"])
        package.__getattr__.assert_not_called()
        self.assertEqual([(item.owner, item.name) for item in bindings], [(package, "worker"), (child, "run")])
        self.assertEqual(package.worker(3), 6)

    def test_install_and_restore_preserve_rebound_functions(self):
        module = self.package
        module.__all__ = ["compute"]
        module.compute = lambda x: x + 1
        bindings = discover_loaded_custom_apis([module.__name__])
        module.compute = replacement = lambda x: x + 2
        self.service.register_configured_apis(bindings)
        self.assertIs(module.compute, replacement)
        self.register()
        self.assertIsNot(module.compute, replacement)
        module.compute = latest = lambda x: x + 3
        self.service.restore_custom_api(module, "compute")
        self.assertIs(module.compute, latest)

    def test_dispatch_attributes_and_disabled_fast_path(self):
        self.package.compute = singledispatch(lambda value: value)
        self.package.__all__ = ["compute"]
        self.register()
        self.package.compute.register(int, lambda value: value * 2)
        with patch.object(Runtime, "is_running", False), patch.object(self.service, "api_template") as template:
            self.assertEqual(self.package.compute(3), 6)
            template.assert_not_called()

    def test_active_wrapper_passes_keyword_arguments(self):
        def compute(value, *, bias):
            return value + bias

        self.package.compute = compute
        self.package.__all__ = ["compute"]
        with patch.object(Runtime, "is_running", True), patch.object(self.service, "build_hook") as hook:
            self.register()
            self.assertEqual(self.package.compute(2, bias=3), 5)
            hook.assert_called_once_with(Const.API, f"{self.package.__name__}.compute.")


class TestPrecisionDebugger(unittest.TestCase):
    json_config = {
        "task": "statistics",
        "dump_path": "/absolute_path",
        "rank": [],
        "step": [],
        "level": "L1",
        "async_dump": False,
    }

    statistics_common_config = CommonConfig(json_config)
    statistics_task_config = StatisticsConfig(json_config)

    def setUp(self):
        # Constructing PrecisionDebugger registers API hooks, which globally patches
        # the real synchronize; restore it after each test.
        sync_target = torch.cuda if api_register.is_gpu else torch.npu
        original_synchronize = sync_target.synchronize
        self.addCleanup(setattr, sync_target, "synchronize", original_synchronize)

    def test_init(self):
        step = get_real_step_or_rank([0, 1, "3-5"], Const.STEP)
        self.assertListEqual(step, [0, 1, 3, 4, 5])
        step = get_real_step_or_rank(["0", 1, "3-5"], Const.STEP)
        self.assertListEqual(step, [0, 1, 3, 4, 5])

    def test_check_input_params(self):
        args = Args(config_path=1)
        with self.assertRaises(MsprobeException) as context:
            PrecisionDebugger._check_input_params(args.config_path, args.task, args.dump_path, args.level)
        self.assertEqual(context.exception.code, MsprobeException.INVALID_PARAM_ERROR)

        args = Args(config_path="/")
        with self.assertRaises(FileCheckException) as context:
            PrecisionDebugger._check_input_params(args.config_path, args.task, args.dump_path, args.level)
        self.assertEqual(context.exception.code, FileCheckException.INVALID_FILE_ERROR)

        args = Args(task=1)
        with self.assertRaises(MsprobeException) as context:
            PrecisionDebugger._check_input_params(args.config_path, args.task, args.dump_path, args.level)
        self.assertEqual(context.exception.code, MsprobeException.INVALID_PARAM_ERROR)

        args = Args(dump_path=1)
        with self.assertRaises(MsprobeException) as context:
            PrecisionDebugger._check_input_params(args.config_path, args.task, args.dump_path, args.level)
        self.assertEqual(context.exception.code, MsprobeException.INVALID_PARAM_ERROR)

        args = Args(level=1)
        with self.assertRaises(MsprobeException) as context:
            PrecisionDebugger._check_input_params(args.config_path, args.task, args.dump_path, args.level)
        self.assertEqual(context.exception.code, MsprobeException.INVALID_PARAM_ERROR)

    def test_config_signature_detects_equal_length_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = os.path.join(tmp_dir, "config.json")
            with open(config_path, "w", encoding="utf-8") as f:
                f.write('{"dump_path": "./dump_a"}')
            stat_result = os.stat(config_path)
            debugger = PrecisionDebugger.__new__(PrecisionDebugger)
            debugger._overrides = {"config_path": config_path}
            first_signature = debugger._get_config_signature()

            with open(config_path, "w", encoding="utf-8") as f:
                f.write('{"dump_path": "./dump_b"}')
            os.utime(config_path, ns=(stat_result.st_atime_ns, stat_result.st_mtime_ns))
            second_signature = debugger._get_config_signature()

            self.assertEqual(first_signature[0], second_signature[0])
            self.assertEqual(first_signature[1], second_signature[1])
            self.assertIsNotNone(first_signature[2])
            self.assertNotEqual(first_signature, second_signature)

    def test_config_signature_unchanged_content_keeps_signature(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = os.path.join(tmp_dir, "config.json")
            with open(config_path, "w", encoding="utf-8") as f:
                f.write('{"dump_path": "./dump_a"}')
            debugger = PrecisionDebugger.__new__(PrecisionDebugger)
            debugger._overrides = {"config_path": config_path}

            self.assertEqual(debugger._get_config_signature(), debugger._get_config_signature())

    def test_config_signature_none_without_config_path(self):
        debugger = PrecisionDebugger.__new__(PrecisionDebugger)
        debugger._overrides = {"config_path": None}
        self.assertIsNone(debugger._get_config_signature())

    def test_start_statistics(self):
        PrecisionDebugger._instance = None
        with patch.object(BasePrecisionDebugger, "_parse_config_path",
                          return_value=(self.statistics_common_config, self.statistics_task_config)):
            debugger = PrecisionDebugger(dump_path="./dump_path")
        debugger.service = MagicMock()
        debugger.config = MagicMock()
        debugger.task = 'statistics'
        debugger.start()
        debugger.service.start.assert_called_once()

    def test_stop_statistics(self):
        PrecisionDebugger._instance = None
        debugger = PrecisionDebugger(dump_path="./dump_path")
        debugger.service = MagicMock()
        debugger.task = ''
        debugger._maybe_reload_config = MagicMock()
        debugger.stop()
        debugger.service.stop.assert_called_once()
        debugger._maybe_reload_config.assert_called_once_with()

    def test_step_statistics(self):
        PrecisionDebugger._instance = None
        debugger = PrecisionDebugger(dump_path="./dump_path")
        debugger.service = MagicMock()
        debugger.task = ''
        debugger._maybe_reload_config = MagicMock()
        debugger.step()
        debugger.service.step.assert_called_once()
        debugger._maybe_reload_config.assert_called_once_with()

    def test_start_statistics_with_reload(self):
        PrecisionDebugger._instance = None
        with patch.object(BasePrecisionDebugger, "_parse_config_path",
                          return_value=(self.statistics_common_config, self.statistics_task_config)):
            debugger = PrecisionDebugger(dump_path="./dump_path")
        debugger.service = MagicMock()
        debugger.config = MagicMock()
        debugger.task = 'statistics'
        debugger._maybe_reload_config = MagicMock()
        debugger.start()
        debugger.service.start.assert_called_once()
        debugger._maybe_reload_config.assert_called_once_with()
