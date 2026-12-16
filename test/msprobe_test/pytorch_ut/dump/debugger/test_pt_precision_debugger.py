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
import re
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
from msprobe.core.common.file_utils import FileChecker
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

    # ========== _resolve_module_path tests ==========

    def test_resolve_valid_single_module(self):
        result = PrecisionDebugger._resolve_module_path("os")
        self.assertIs(result, sys.modules["os"])

    def test_resolve_valid_nested_module(self):
        result = PrecisionDebugger._resolve_module_path("os.path")
        self.assertIs(result, os.path)

    def test_resolve_already_loaded_module(self):
        result = PrecisionDebugger._resolve_module_path("sys")
        self.assertIs(result, sys.modules["sys"])

    def test_resolve_empty_string_raises(self):
        with self.assertRaises(MsprobeException) as ctx:
            PrecisionDebugger._resolve_module_path("")
        self.assertEqual(ctx.exception.code, MsprobeException.INVALID_CHAR_ERROR)

    def test_resolve_non_string_raises(self):
        with self.assertRaises(MsprobeException) as ctx:
            PrecisionDebugger._resolve_module_path(123)
        self.assertEqual(ctx.exception.code, MsprobeException.INVALID_CHAR_ERROR)

    def test_resolve_path_traversal_raises(self):
        for malicious in ["../etc/passwd", "os;rm -rf /", "__import__('subprocess')"]:
            with self.assertRaises(MsprobeException, msg=f"Should reject: {malicious}"):
                PrecisionDebugger._resolve_module_path(malicious)

    def test_resolve_overly_long_string_raises(self):
        long_path = "a" * (Const.MAX_MODULE_PATH_LEN + 1)
        with self.assertRaises(MsprobeException):
            PrecisionDebugger._resolve_module_path(long_path)

    def test_resolve_numeric_start_raises(self):
        with self.assertRaises(MsprobeException):
            PrecisionDebugger._resolve_module_path("123module")

    def test_resolve_max_length_accepted(self):
        valid_path = "a" * Const.MAX_MODULE_PATH_LEN
        with self.assertRaises((MsprobeException, ImportError)):
            PrecisionDebugger._resolve_module_path(valid_path)

    # ========== _load_custom_api_from_yaml tests ==========

    @staticmethod
    def _create_debugger_without_init():
        obj = PrecisionDebugger.__new__(PrecisionDebugger)
        obj._custom_api_auto_registered = set()
        obj._custom_api_pending = []
        obj._custom_api_warned = set()
        return obj

    def test_load_yaml_dir_not_exist(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check",
                          side_effect=FileCheckException(FileCheckException.INVALID_FILE_ERROR)):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(result, [])

    def test_load_yaml_dir_is_symlink(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check",
                          side_effect=FileCheckException(FileCheckException.SOFT_LINK_ERROR)):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(result, [])

    def test_load_yaml_file_not_readable(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   side_effect=FileCheckException(FileCheckException.INVALID_FILE_ERROR)):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(result, [])

    def test_load_yaml_content_not_dict(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value=["not", "a", "dict"]):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(result, [])

    def test_load_yaml_empty_dict(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value={}):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(result, [])

    def test_load_yaml_valid_entries(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value={
                       "torch.nn": ["Conv2d", "Linear"],
                       "torch.nn.functional": "relu",
                   }):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], {"module": "torch.nn", "api": "Conv2d",
                                      "prefix": "torch.nn"})
        self.assertEqual(result[1], {"module": "torch.nn", "api": "Linear",
                                      "prefix": "torch.nn"})
        self.assertEqual(result[2], {"module": "torch.nn.functional", "api": "relu",
                                      "prefix": "torch.nn.functional"})

    def test_load_yaml_filter_invalid_module_path(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value={
                       "../etc/passwd": ["evil"],
                       "torch.nn": ["Conv2d"],
                       "os;rm -rf": ["bad"],
                   }):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["module"], "torch.nn")

    def test_load_yaml_filter_invalid_api_name(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value={
                       "torch.nn": ["Conv2d", "exec()", "a;print(1)"],
                   }):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["api"], "Conv2d")

    def test_load_yaml_filter_non_string_module_path(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value={
                       123: ["test"],
                       None: ["test"],
                       "torch.nn": ["Conv2d"],
                   }):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["module"], "torch.nn")

    def test_load_yaml_api_list_not_list_or_str(self):
        debugger = self._create_debugger_without_init()
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value={
                       "torch.nn": 123,
                       "torch.nn.functional": ["relu"],
                   }):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["api"], "relu")

    def test_load_yaml_module_path_too_long(self):
        debugger = self._create_debugger_without_init()
        long_module = "a" * (Const.MAX_MODULE_PATH_LEN + 1)
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value={
                       long_module: ["test"],
                       "torch.nn": ["Conv2d"],
                   }):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["module"], "torch.nn")

    def test_load_yaml_api_name_too_long(self):
        debugger = self._create_debugger_without_init()
        long_api = "a" * (Const.MAX_API_NAME_LEN + 1)
        with patch.object(FileChecker, "common_check", return_value="/fake/api_dump"), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.load_yaml",
                   return_value={
                       "torch.nn": [long_api, "Conv2d"],
                   }):
            result = debugger._load_custom_api_from_yaml()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["api"], "Conv2d")

    # ========== _auto_register_custom_api dedup tests ==========

    def test_auto_register_custom_api_warns_once(self):
        debugger = self._create_debugger_without_init()
        item = {"module": "fake.module", "api": "fake_api", "prefix": "fake.module"}
        with patch.object(PrecisionDebugger, "_load_custom_api_from_yaml", return_value=[item]), \
             patch.object(PrecisionDebugger, "_resolve_module_path",
                          side_effect=AttributeError("no attr")), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.logger") as mock_logger:
            debugger._auto_register_custom_api(force_retry=False)
            debugger._auto_register_custom_api(force_retry=False)
        self.assertEqual(mock_logger.warning.call_count, 1)

    def test_auto_register_custom_api_warns_on_error_change(self):
        debugger = self._create_debugger_without_init()
        item = {"module": "fake.module", "api": "fake_api", "prefix": "fake.module"}
        with patch.object(PrecisionDebugger, "_load_custom_api_from_yaml", return_value=[item]), \
             patch("msprobe.pytorch.dump.debugger.precision_debugger.logger") as mock_logger:
            with patch.object(PrecisionDebugger, "_resolve_module_path",
                              side_effect=AttributeError("no attr")):
                debugger._auto_register_custom_api(force_retry=False)
            with patch.object(PrecisionDebugger, "_resolve_module_path",
                              side_effect=ImportError("no module")):
                debugger._auto_register_custom_api(force_retry=False)
        self.assertEqual(mock_logger.warning.call_count, 2)

    def test_clear_custom_api_warned(self):
        debugger = self._create_debugger_without_init()
        debugger._custom_api_warned = {
            ("m1", "a1", "err1"),
            ("m1", "a1", "err2"),
            ("m2", "a2", "err1"),
        }
        debugger._clear_custom_api_warned("m1", "a1")
        self.assertEqual(debugger._custom_api_warned, {("m2", "a2", "err1")})

    # ========== Validation regex tests ==========

    def test_module_path_pattern_valid(self):
        valid = ["torch", "torch.nn", "torch.nn.functional",
                 "my_module", "_private", "Module123", "a.b.c.d"]
        for p in valid:
            self.assertIsNotNone(
                re.match(Const.PY_MODULE_PATH_PATTERN, p),
                f"Should accept: {p}"
            )

    def test_module_path_pattern_invalid(self):
        invalid = ["../etc/passwd", "os;rm -rf /", "exec()", "",
                   "__import__('os')", "module path", "123start"]
        for p in invalid:
            self.assertIsNone(
                re.match(Const.PY_MODULE_PATH_PATTERN, p),
                f"Should reject: {p}"
            )

    def test_api_name_pattern_valid(self):
        valid = ["conv2d", "_forward", "relu", "BatchNorm2d", "a1b2"]
        for n in valid:
            self.assertIsNotNone(
                re.match(Const.PY_IDENTIFIER_PATTERN, n),
                f"Should accept: {n}"
            )

    def test_api_name_pattern_invalid(self):
        invalid = ["exec()", "x;print(1)", "a b", "", "123", "a.b"]
        for n in invalid:
            self.assertIsNone(
                re.match(Const.PY_IDENTIFIER_PATTERN, n),
                f"Should reject: {n}"
            )
