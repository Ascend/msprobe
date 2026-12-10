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

import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import torch


def _build_aclgraph_dumper_import_env():
    import msprobe

    fake_aclgraph_dump = types.ModuleType("msprobe.pytorch.aclgraph_dump")
    fake_aclgraph_dump.acl_save = MagicMock(side_effect=lambda tensor, path: tensor)
    fake_aclgraph_dump.acl_tensor_save = MagicMock(
        side_effect=lambda tensor, path, api_name, is_call_start=False, switch=None, **kwargs: tensor
    )
    fake_aclgraph_dump.acl_stat = MagicMock(side_effect=lambda tensor, tag, switch=None, **kwargs: tensor)
    fake_aclgraph_dump.get_acl_stat_dict = MagicMock(return_value={})
    fake_aclgraph_dump.set_acl_stat_switch = MagicMock()

    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu.npu = types.SimpleNamespace(synchronize=MagicMock())

    pytorch_pkg_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python", "msprobe", "pytorch")
    )
    fake_pytorch_pkg = types.ModuleType("msprobe.pytorch")
    fake_pytorch_pkg.__path__ = [pytorch_pkg_dir]
    modules_patcher = patch.dict(
        sys.modules,
        {
            "msprobe.pytorch": fake_pytorch_pkg,
            "msprobe.pytorch.aclgraph_dump": fake_aclgraph_dump,
            "torch_npu": fake_torch_npu,
        },
    )
    pytorch_attr_patcher = patch.object(msprobe, "pytorch", fake_pytorch_pkg, create=True)
    return modules_patcher, pytorch_attr_patcher, pytorch_pkg_dir, fake_aclgraph_dump, fake_torch_npu


def _load_aclgraph_dumper_module(pytorch_pkg_dir):
    sys.modules.pop("msprobe.pytorch.aclgraph_dumper", None)
    importlib.invalidate_caches()

    module_name = "msprobe.pytorch.aclgraph_dumper"
    module_path = os.path.join(pytorch_pkg_dir, "aclgraph_dumper.py")
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_aclgraph_dump_api_module(pytorch_pkg_dir):
    module_name = "msprobe.pytorch.aclgraph_dump"
    module_path = os.path.join(pytorch_pkg_dir, "aclgraph_dump", "__init__.py")

    fake_msprobe = types.ModuleType("msprobe")
    fake_msprobe.__path__ = []
    fake_pytorch = types.ModuleType("msprobe.pytorch")
    fake_pytorch.__path__ = []
    fake_lib = types.ModuleType("msprobe.lib")
    fake_extension = types.ModuleType("msprobe.lib.aclgraph_dump_ext")
    fake_lib.aclgraph_dump_ext = fake_extension
    fake_torch_npu = types.ModuleType("torch_npu")

    acl_save_op = MagicMock(side_effect=lambda tensor, path: tensor)
    acl_save_op.default = MagicMock()
    acl_tensor_save_op = MagicMock(
        side_effect=lambda tensor, path, api_name, is_call_start=False, switch=None: tensor
    )
    acl_tensor_save_op.default = MagicMock()
    acl_stat_op = MagicMock(
        side_effect=lambda tensor, stats, tag, switch=None: tensor
    )
    acl_stat_op.default = MagicMock()
    fake_ops = types.SimpleNamespace(
        acl_save=acl_save_op,
        acl_tensor_save=acl_tensor_save_op,
        acl_stat=acl_stat_op,
    )
    modules_patcher = patch.dict(
        sys.modules,
        {
            "msprobe": fake_msprobe,
            "msprobe.pytorch": fake_pytorch,
            "msprobe.lib": fake_lib,
            "msprobe.lib.aclgraph_dump_ext": fake_extension,
            "torch_npu": fake_torch_npu,
        },
    )
    ops_patcher = patch.object(torch.ops, "my_ns", fake_ops)
    modules_patcher.start()
    ops_patcher.start()

    spec = importlib.util.spec_from_file_location(
        module_name, module_path, submodule_search_locations=[os.path.dirname(module_path)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module, fake_ops, modules_patcher, ops_patcher


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)

    def forward(self, x):
        return self.linear(x)


class KwModel(torch.nn.Module):
    def forward(self, x, bias=None):
        if bias is None:
            return x + 1
        return x + bias


class OnlyRootModel(torch.nn.Module):
    def forward(self, x):
        return x.relu()


class SimpleIterable:
    def __init__(self, *values):
        self._values = values

    def __iter__(self):
        return iter(self._values)


class FakeSchema:
    def __init__(self, name):
        self.name = name


class FakeFunc:
    def __init__(self, func_text, result=None, schema_name=None, overloadname="default"):
        self._func_text = func_text
        self._result = result
        self._schema = FakeSchema(schema_name) if schema_name is not None else None
        self.overloadname = overloadname
        self.calls = []

    def __str__(self):
        return self._func_text

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self._result is not None:
            return self._result
        return args[0] if args else None


class TestAclGraphDumper(unittest.TestCase):
    def setUp(self):
        modules_patcher, pytorch_attr_patcher, pytorch_pkg_dir, aclgraph_dump_stub, torch_npu_stub = (
            _build_aclgraph_dumper_import_env()
        )
        self._modules_patcher = modules_patcher
        self._pytorch_attr_patcher = pytorch_attr_patcher
        self._modules_patcher.start()
        self._pytorch_attr_patcher.start()
        self.module = _load_aclgraph_dumper_module(pytorch_pkg_dir)
        self.AclGraphDumper = self.module.AclGraphDumper
        self.aclgraph_dump_stub = aclgraph_dump_stub
        self.torch_npu_stub = torch_npu_stub

    def tearDown(self):
        sys.modules.pop("msprobe.pytorch.aclgraph_dumper", None)
        importlib.invalidate_caches()
        self._pytorch_attr_patcher.stop()
        self._modules_patcher.stop()

    def make_dumper(self, dump_path="./dump", keywords=None, level="mix", rank=None, rank_id=0,
                    task="statistics", slice_info=None, detail=False):
        with patch.object(
            self.AclGraphDumper,
            "_load_msprobe_config",
            return_value=(task, dump_path, keywords or [], [], level, rank, slice_info or [], detail, True),
        ), \
                patch.object(self.AclGraphDumper, "_resolve_config_path", return_value="./config.json"), \
                patch.object(self.AclGraphDumper, "_get_config_signature", return_value=(1, 1)), \
                patch.object(self.AclGraphDumper, "_validate_dump_path", return_value=dump_path), \
                patch.object(self.AclGraphDumper, "_resolve_rank_id", return_value=rank_id):
            return self.AclGraphDumper(config_path="./config.json")

    def test_config_signature_detects_equal_length_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = os.path.join(tmp_dir, "config.json")
            with open(config_path, "w", encoding="utf-8") as f:
                f.write('{"dump_path": "./dump_a"}')
            stat_result = os.stat(config_path)
            first_signature = self.AclGraphDumper._get_config_signature(config_path)

            with open(config_path, "w", encoding="utf-8") as f:
                f.write('{"dump_path": "./dump_b"}')
            os.utime(config_path, ns=(stat_result.st_atime_ns, stat_result.st_mtime_ns))
            second_signature = self.AclGraphDumper._get_config_signature(config_path)

            self.assertEqual(first_signature[:2], second_signature[:2])
            self.assertNotEqual(first_signature[2], second_signature[2])

    def test_iter_tensors_when_values_include_iterator_then_preserves_iterator(self):
        tensor_a = torch.randn(1)
        tensor_b = torch.randn(1)
        tensor_c = torch.randn(1)
        tensor_d = torch.randn(1)
        stream = iter([tensor_d])
        value = {
            "a": tensor_a,
            "b": (tensor_b, [tensor_c, stream]),
            "c": SimpleIterable(tensor_d),
            "ignored": "text",
        }

        result = list(self.module._iter_tensors(value))

        self.assertEqual(
            [prefix for prefix, _ in result],
            ["a", "b.0", "b.1.0", "c.0"],
        )
        self.assertEqual([tensor for _, tensor in result], [tensor_a, tensor_b, tensor_c, tensor_d])
        self.assertIs(next(stream), tensor_d)
        self.assertEqual([prefix for prefix, _ in self.module._iter_tensors(tensor_a)], ["0"])
        self.assertEqual([prefix for prefix, _ in self.module._iter_tensors((tensor_a, tensor_b))], ["0", "1"])
        self.assertEqual(list(self.module._iter_tensors("abc")), [])

    def test_nan_check_config_defaults_and_detail_mode(self):
        config = {"task": "nan_check", "dump_path": "./dump"}
        with patch.object(self.module, "check_and_get_real_path", return_value="config.json"), \
                patch.object(self.module, "load_json", return_value=config):
            self.assertTrue(self.AclGraphDumper._load_msprobe_config("config.json")[-2])
            config["nan_check"] = {}
            self.assertTrue(self.AclGraphDumper._load_msprobe_config("config.json")[-2])
            for value in (False, True):
                config["nan_check"] = {"detail": value}
                self.assertIs(self.AclGraphDumper._load_msprobe_config("config.json")[-2], value)
            for value in ("true", 1, None):
                config["nan_check"] = {"detail": value}
                with self.subTest(detail=value), self.assertRaisesRegex(TypeError, "nan_check.detail"):
                    self.AclGraphDumper._load_msprobe_config("config.json")
            config["nan_check"] = {"check_mode": "slot"}
            with self.assertRaises(ValueError):
                self.AclGraphDumper._load_msprobe_config("config.json")

    def test_nan_check_l0_l1_and_mix_reuse_collection_without_recursion(self):
        for level in ("L0", "L1", "mix"):
            for detail in (False, True):
                with self.subTest(level=level, detail=detail):
                    dumper = self.make_dumper(task="nan_check", level=level, detail=detail)
                    model = OnlyRootModel()
                    self.aclgraph_dump_stub.acl_stat.reset_mock()
                    self.aclgraph_dump_stub.acl_tensor_save.reset_mock()
                    dumper.start(model)
                    x = torch.tensor([1., float("nan")])
                    torch.testing.assert_close(model(x), x.relu(), equal_nan=True)
                    calls = self.aclgraph_dump_stub.acl_stat.call_args_list
                    expected = 2 if level == "mix" else 1
                    flags = [call for call in calls if not call.args[1].startswith(self.module.NAN_STATS_PREFIX)]
                    metadata = [call for call in calls if call.args[1].startswith(self.module.NAN_STATS_PREFIX)]
                    self.assertEqual(len(flags), expected * 2 if detail else 0)
                    self.assertTrue(all(call.args[0].numel() == 1 for call in flags))
                    self.assertTrue(all(call.args[0].numel() == 0 for call in metadata))
                    self.assertEqual(len(calls), expected * 4 if detail else 0)
                    self.assertEqual(self.aclgraph_dump_stub.acl_tensor_save.call_count, expected * 2)

    def test_nan_check_step_cleans_warmup_and_archives_files(self):
        for detail in (False, True):
            with self.subTest(detail=detail), tempfile.TemporaryDirectory() as directory:
                dumper = self.make_dumper(task="nan_check", dump_path=directory, level="L0", detail=detail)
                dumper.start(OnlyRootModel())
                with patch.object(dumper, "_refresh_dump_enable"), \
                        patch.object(self.module, "save_json") as save:
                    with open(os.path.join(dumper._tensor_data_dir_path, "warmup.pt"), "wb"):
                        pass
                    dumper.step(dump=False)
                    save.assert_not_called()
                    self.assertEqual(dumper.step_id, 0)
                    self.assertEqual(os.listdir(dumper._tensor_data_dir_path), [])
                filename = "Module.__root__.OnlyRootModel.0.output.0.pt"
                with open(os.path.join(dumper._tensor_data_dir_path, filename), "wb") as handle:
                    handle.write(b"nan")
                self.aclgraph_dump_stub.get_acl_stat_dict.return_value = {
                    f"{self.module.NAN_FLAG_PREFIX}Module.__root__.OnlyRootModel.0.forward.output.0": {"max": 1},
                    f"{self.module.NAN_STATS_PREFIX}Module.__root__.OnlyRootModel.0.forward.output.0": {
                        "dtype": "Float", "shape": [2, 0],
                    },
                } if detail else {}
                destination = dumper._step_tensor_data_dir()
                with patch.object(dumper, "_refresh_dump_enable"), \
                        patch.object(self.module, "save_json") as save:
                    dumper.step()
                if detail:
                    result = save.call_args.args[1]
                    self.assertEqual(result["task"], "nan_check")
                    record = result["data"]["Module.__root__.OnlyRootModel.forward.0"]["output"][0]
                    self.assertEqual(record["is_nan"], 1)
                    self.assertNotIn(self.module.Const.MAX, record)
                    self.assertEqual(record["data_name"], filename)
                    self.assertEqual(result["dump_data_dir"], destination)
                else:
                    save.assert_not_called()
                self.assertTrue(os.path.isfile(os.path.join(destination, filename)))
                self.assertEqual(os.listdir(dumper._tensor_data_dir_path), [])
                self.assertEqual(dumper.step_id, 1)

    def test_nan_check_does_not_write_empty_steps(self):
        dumper = self.make_dumper(task="nan_check", detail=True)
        dumper._running = True
        with patch.object(dumper, "_refresh_dump_enable"), patch.object(self.module, "save_json") as save:
            dumper.step()
        save.assert_not_called()
        self.assertEqual(dumper.step_id, 1)

    def test_nan_check_uses_scalar_flags_and_preserves_strided_inputs(self):
        dumper = self.make_dumper(task="nan_check", slice_info=[{"end": 1}], detail=True)
        dumper._tensor_data_dir_path = "nan_tensors"
        samples = [
            (torch.tensor([1., float("nan")]), True),
            (torch.tensor([[1., float("nan")], [2., 3.]]).t(), True),
            (torch.tensor([float("inf"), -float("inf"), 1.]), False),
            (torch.tensor([complex(1., float("nan"))]), True),
            (torch.tensor([complex(float("nan"), 1.)]), True),
            (torch.empty(0), False),
            (torch.ones(3, dtype=torch.int64), False),
            (torch.ones(3, dtype=torch.bool), False),
            (torch.tensor(float("nan"), requires_grad=True), True),
        ]
        for dtype_name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz",
                           "float8_e8m0fnu", "float4_e2m1fn_x2"):
            dtype = getattr(torch, dtype_name, None)
            if dtype is not None:
                low = torch.zeros(4, dtype=torch.uint8).view(dtype)
                with patch.object(torch.Tensor, "unsqueeze", side_effect=AssertionError("unexpected flag view")):
                    self.assertIsNone(dumper._nan_flag(low))
                samples.append((low, None))
                samples.append((torch.empty(0, dtype=torch.uint8).view(dtype), False))
        for x, expected in samples:
            with self.subTest(dtype=x.dtype, shape=x.shape), \
                    patch.object(torch, "isnan", wraps=torch.isnan) as isnan:
                dumper._collect("scope", "output", x, mark_forward_start=True)
                call, info = self.aclgraph_dump_stub.acl_stat.call_args_list[-2:]
                self.assertFalse(call.args[0].requires_grad)
                if expected is None:
                    self.assertIs(call.args[0], info.args[0])
                    isnan.assert_not_called()
                else:
                    self.assertEqual(call.args[0].numel(), 1)
                    self.assertEqual(bool(call.args[0]), expected)
                self.assertEqual(info.args[0].dtype, x.dtype)
                self.assertEqual(info.args[0].shape, (*x.shape, 0))
                self.assertEqual(info.args[0].numel(), 0)
                self.assertTrue(all(item.args[0].numel() == 1 for item in isnan.call_args_list))
                save = self.aclgraph_dump_stub.acl_tensor_save.call_args
                self.assertEqual(save.args[0].data_ptr(), x.data_ptr())
                self.assertEqual(save.args[0].shape, x.shape)
                self.assertTrue(save.args[1].startswith("nan_tensors"))
                self.assertEqual(save.args[2], "scope")
                self.assertTrue(call.args[1].startswith(self.module.NAN_FLAG_PREFIX))
                self.assertEqual(bool(save.args[4]), bool(expected))

    def test_nan_check_unknown_flags_preserve_output_gate_and_original_tensors(self):
        dtype = getattr(torch, "float8_e4m3fn", None)
        if dtype is None:
            self.skipTest("FP8 dtype unavailable")
        low = torch.zeros(4, dtype=torch.uint8).view(dtype)
        for detail in (False, True):
            for nan in (False, True):
                with self.subTest(detail=detail, nan=nan):
                    dumper = self.make_dumper(task="nan_check", detail=detail)
                    dumper._tensor_data_dir_path = "nan_tensors"
                    self.aclgraph_dump_stub.acl_stat.reset_mock()
                    self.aclgraph_dump_stub.acl_tensor_save.reset_mock()
                    other = torch.tensor(float("nan") if nan else 1.)
                    dumper._collect_nan_check("scope", (low, other), [("input", "0", low)])
                    saves = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
                    self.assertEqual(len(saves), 3)
                    self.assertTrue(all(bool(call.args[4]) == nan for call in saves))
                    self.assertEqual([call.args[0].dtype for call in saves], [dtype, dtype, other.dtype])
                    calls = self.aclgraph_dump_stub.acl_stat.call_args_list
                    self.assertEqual(len(calls), 6 if detail else 0)
                    if detail:
                        self.assertIn(self.module.FORWARD_START_MARKER, calls[0].args[1])
                        self.assertEqual(bool(calls[4].args[0]), nan)

    def test_nan_check_skips_empty_keyword_apis(self):
        dumper = self.make_dumper(task="nan_check", level="L1", detail=True)
        dumper._tensor_data_dir_path = "nan_tensors"
        x = torch.ones(2)
        with self.module._AclTorchDispatchMode(dumper):
            torch.empty(2)
            torch.empty_like(x)
            torch.empty_strided((2,), (1,))
            x.new_empty(2)
            x.new_empty_strided((2,), (1,))
        result = torch.full((2,), float("nan"))
        for schema_name in ("npu::empty_with_format", "npu::empty_with_swapped_memory", "aten::_empty_affine_quantized"):
            function = FakeFunc(schema_name.replace("::", ".") + ".default", result=result,
                                schema_name=schema_name)
            output = self.module._AclTorchDispatchMode(dumper).__torch_dispatch__(function, (), (), {})
            self.assertIs(output, result)
            self.assertEqual(len(function.calls), 1)
        self.aclgraph_dump_stub.acl_stat.assert_not_called()
        self.aclgraph_dump_stub.acl_tensor_save.assert_not_called()

    def test_nan_check_collects_nan_created_by_dtype_view(self):
        for detail in (False, True):
            with self.subTest(detail=detail):
                dumper = self.make_dumper(task="nan_check", level="L1", detail=detail)
                dumper._tensor_data_dir_path = "nan_tensors"
                self.aclgraph_dump_stub.acl_stat.reset_mock()
                self.aclgraph_dump_stub.acl_tensor_save.reset_mock()
                x = torch.tensor([-1], dtype=torch.int32)
                with self.module._AclTorchDispatchMode(dumper):
                    output = x.view(torch.float32)
                self.assertTrue(torch.isnan(output).all())
                calls = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
                saves = [call for call in calls if "Aten.view" in call.args[2]]
                save, = [call for call in saves if ".output" in call.args[1]]
                self.assertEqual(len(saves), 2)
                self.assertEqual(save.args[0].data_ptr(), output.data_ptr())
                self.assertTrue(bool(save.args[4]))
                self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, len(calls) * 2 if detail else 0)

    def test_nan_check_collects_mutated_output_arguments(self):
        dumper = self.make_dumper(task="nan_check", level="L1", detail=True)
        dumper._tensor_data_dir_path = "nan_tensors"
        mode = self.module._AclTorchDispatchMode(dumper)
        for return_type in ("()", "Tensor"):
            schema = torch._C.parse_schema(f"test::compute(Tensor input, Tensor(a!) result) -> {return_type}")

            def compute(input_tensor, result):
                result.fill_(float("nan"))
                return input_tensor.clone() if return_type == "Tensor" else None

            for keyword_output in (False, True):
                with self.subTest(return_type=return_type, keyword_output=keyword_output):
                    self.aclgraph_dump_stub.acl_stat.reset_mock()
                    x, out = torch.ones(2), torch.zeros(2)
                    args, kwargs = ((x,), {"result": out}) if keyword_output else ((x, out), {})
                    operation = MagicMock(side_effect=compute, _schema=schema, overloadname="default")
                    result = mode.__torch_dispatch__(operation, (), args, kwargs)
                    operation.assert_called_once_with(*args, **kwargs)
                    self.assertEqual(result is None, return_type == "()")
                    input_suffix = ".input_kwargs.result" if keyword_output else ".input.1"
                    input_flags = [call for call in self.aclgraph_dump_stub.acl_stat.call_args_list
                                   if call.args[1].endswith(input_suffix)
                                   and not call.args[1].startswith(self.module.NAN_STATS_PREFIX)]
                    self.assertEqual([bool(call.args[0]) for call in input_flags], [True])
                    calls = [call for call in self.aclgraph_dump_stub.acl_stat.call_args_list
                             if not call.args[1].startswith(self.module.NAN_STATS_PREFIX) and ".output" in call.args[1]]
                    self.assertEqual([bool(call.args[0]) for call in calls], [False, True])
                    self.assertTrue(all(".output." in call.args[1] for call in calls))

    def test_nan_check_save_gate_uses_only_post_operation_outputs(self):
        dumper = self.make_dumper(task="nan_check", level="L1", detail=True)
        dumper._tensor_data_dir_path = "nan_tensors"
        out = torch.full((2,), float("nan"))
        view = out.view(2)
        cases = (
            ("nan_to_num", torch.tensor([float("nan"), 2.]), torch.nan_to_num, False),
            ("fill_", torch.tensor([float("nan"), 2.]), lambda x: x.fill_(0), False),
            ("out", torch.ones(2), lambda x: torch.add(x, x, out=view), False),
        )
        for name, x, operation, expected in cases:
            with self.subTest(operator=name):
                self.aclgraph_dump_stub.acl_stat.reset_mock()
                with self.module._AclTorchDispatchMode(dumper):
                    operation(x)
                flags = [call for call in self.aclgraph_dump_stub.acl_stat.call_args_list
                         if not call.args[1].startswith(self.module.NAN_STATS_PREFIX) and ".output" in call.args[1]]
                self.assertEqual([bool(call.args[0]) for call in flags], [expected])
                self.assertTrue(all(".output" in call.args[1] for call in flags))

    def test_nan_check_saves_all_call_tensors_when_any_output_has_nan(self):
        class Model(torch.nn.Module):
            def forward(self, x, other=None):
                x.fill_(float("nan"))
                return (torch.ones_like(x), x + other, *(torch.ones_like(x) for _ in range(5)))

        for detail in (False, True):
            with self.subTest(detail=detail):
                self.aclgraph_dump_stub.acl_stat.reset_mock()
                self.aclgraph_dump_stub.acl_tensor_save.reset_mock()
                dumper = self.make_dumper(task="nan_check", level="L0", detail=detail)
                model = Model()
                dumper.start(model)
                x = torch.ones(2)
                model(x, other=torch.zeros(2))
                saves = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
                expected = [True, False, False, True, *([False] * 5)]
                self.assertEqual(len(saves), len(expected))
                self.assertTrue(all(bool(call.args[4]) for call in saves))
                self.assertEqual([call.args[3] for call in saves], [True, *([False] * 8)])
                self.assertEqual(saves[0].args[0].data_ptr(), x.data_ptr())
                self.assertEqual([bool(torch.isnan(call.args[0]).any()) for call in saves], expected)
                flags = [call for call in self.aclgraph_dump_stub.acl_stat.call_args_list
                         if not call.args[1].startswith(self.module.NAN_STATS_PREFIX)]
                self.assertEqual([bool(call.args[0]) for call in flags], expected if detail else [])

    def test_nan_check_collects_inplace_inputs_after_operation(self):
        dumper = self.make_dumper(task="nan_check", level="L1", detail=True)
        dumper._tensor_data_dir_path = "nan_tensors"
        for creates_nan in (False, True):
            with self.subTest(creates_nan=creates_nan):
                self.aclgraph_dump_stub.acl_stat.reset_mock()
                self.aclgraph_dump_stub.acl_tensor_save.reset_mock()
                x = torch.ones(2) if creates_nan else torch.full((2,), float("nan"))
                with self.module._AclTorchDispatchMode(dumper):
                    if creates_nan:
                        x.add_(float("nan"))
                    else:
                        x.nan_to_num_()
                saves = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
                self.assertEqual(len(saves), 2)
                self.assertTrue(all(call.args[0].data_ptr() == x.data_ptr() for call in saves))
                self.assertTrue(all(bool(call.args[4]) == creates_nan for call in saves))
                flags = [call for call in self.aclgraph_dump_stub.acl_stat.call_args_list
                         if not call.args[1].startswith(self.module.NAN_STATS_PREFIX)]
                self.assertEqual([bool(call.args[0]) for call in flags], [creates_nan, creates_nan])

    def test_nan_check_module_uses_all_fallback_outputs_to_decide_saving(self):
        class WriteOnly(torch.nn.Module):
            def forward(self, value, *, out):
                out.fill_(2.0)

        with tempfile.TemporaryDirectory() as dump_path:
            dumper = self.make_dumper(task="nan_check", level="L0", dump_path=dump_path)
            model = WriteOnly()
            dumper.start(model)
            save = self.aclgraph_dump_stub.acl_tensor_save
            for input_value, expected_hit in ((1.0, False), (float("nan"), True)):
                with self.subTest(expected_hit=expected_hit):
                    save.reset_mock()
                    self.assertIsNone(model(torch.tensor([input_value]), out=torch.zeros(1)))
                    self.assertEqual([bool(call.args[4]) for call in save.call_args_list], [expected_hit] * 4)
                    self.assertTrue(save.call_args_list[2].args[1].endswith(".output.0.pt"))
                    self.assertTrue(save.call_args_list[3].args[1].endswith(".output.1.pt"))
                    self.assertEqual(save.call_args_list[3].args[0].item(), 2.0)

    def test_tensor_collects_api_inputs_before_inplace_and_out_operations(self):
        dumper = self.make_dumper(task="tensor", level="L1", keywords=["Aten.add"])
        dumper._tensor_data_dir_path = "tensor_data"
        saves = []

        def save(tensor, path, api_name, is_call_start, switch):
            saves.append((Path(path).name.removeprefix(f"{api_name}."), tensor.item(), is_call_start))

        self.aclgraph_dump_stub.acl_tensor_save.side_effect = save
        x, other, out = torch.tensor([1.0]), torch.tensor([4.0]), torch.zeros(1)
        with self.module._AclTorchDispatchMode(dumper):
            x.add_(2.0)
            result = torch.add(x, other, out=out)

        self.assertIs(result, out)
        self.assertEqual(
            saves,
            [
                ("input.0.pt", 1.0, True),
                ("output.0.pt", 3.0, False),
                ("input.0.pt", 3.0, True),
                ("input.1.pt", 4.0, False),
                ("input_kwargs.out.pt", 0.0, False),
                ("output.0.pt", 7.0, False),
            ],
        )

    def test_tensor_collects_api_inputs_as_outputs_when_api_returns_none(self):
        dumper = self.make_dumper(task="tensor", level="L1", keywords=["Aten._foreach_add_"])
        dumper._tensor_data_dir_path = "tensor_data"
        saves = []

        def save(tensor, path, api_name, is_call_start, switch):
            saves.append((Path(path).name.removeprefix(f"{api_name}."), tensor.item(), is_call_start))

        self.aclgraph_dump_stub.acl_tensor_save.side_effect = save
        tensors = [torch.tensor([1.0]), torch.tensor([4.0])]
        with self.module._AclTorchDispatchMode(dumper):
            result = torch.ops.aten._foreach_add_.Scalar(tensors, 2.0)

        self.assertIsNone(result)
        self.assertEqual(
            saves,
            [
                ("input.0.0.pt", 1.0, True),
                ("input.0.1.pt", 4.0, False),
                ("output.0.pt", 3.0, False),
                ("output.1.pt", 6.0, False),
            ],
        )

    def test_tensor_and_statistics_collect_both_values_of_out_buffer(self):
        saved_values = {}

        def save(tensor, path, scope, is_call_start, switch):
            key = Path(path).stem.removeprefix(f"{scope}.")
            saved_values[key] = tensor.item()

        def stat(tensor, tag, switch):
            key = tag.removeprefix("probe.write.").replace(f".{self.module.FORWARD_START_MARKER}", "")
            saved_values[key] = tensor.item()

        def write(value, *, out):
            torch.ops.aten.add.Scalar_out(value, 2.0, out=out)

        for task, target, collect in (
            ("tensor", "acl_tensor_save", save),
            ("statistics", "acl_stat", stat),
        ):
            with self.subTest(task=task), patch.object(self.module, target, collect):
                saved_values.clear()
                dumper = self.make_dumper(task=task, level="L0")
                dumper._running = True
                dumper._tensor_data_dir_path = "tensor_data"
                wrapped = dumper._make_custom_api_wrapper(write, "probe.write")
                result = wrapped(torch.tensor([1.5]), out=torch.tensor([-17.0]))
                self.assertIsNone(result)
                self.assertEqual(
                    saved_values,
                    {"input.0": 1.5, "input_kwargs.out": -17.0, "output.0": 1.5, "output.1": 3.5},
                )

    def test_nan_check_json_input_flags_and_all_saved_references_follow_output_gate(self):
        stats = {}
        cases = ((1, 0, 0, 0), (0, 1, 1, 0), (0, 0, 0, 1), (None, 0, None, 1), (None, None, None, None))
        paths = ("input.0", "input_kwargs.other", "output.0", "output.1")
        for index, flags in enumerate(cases):
            for io_path, flag in zip(paths, flags):
                key = f"Aten.add.{index}.forward.{io_path}"
                stats[f"{self.module.NAN_FLAG_PREFIX}{key}"] = {"max": flag}
                stats[f"{self.module.NAN_STATS_PREFIX}{key}"] = {"dtype": "Float", "shape": [2, 0]}
        stats[f"{self.module.NAN_FLAG_PREFIX}Aten.sum.0.forward.output"] = {"max": None}
        stats[f"{self.module.NAN_STATS_PREFIX}Aten.sum.0.forward.output"] = {"dtype": "Float", "shape": [0]}
        dumper = self.make_dumper(task="nan_check", detail=True)
        data = dumper._convert_stats_to_dump_data(dumper._convert_nan_stats(stats))
        for index, flags in enumerate(cases):
            call = data[f"Aten.add.{index}.forward"]
            records = [call["input_args"][0], call["input_kwargs"]["other"], *call["output"]]
            hit = any(flags[2:])
            self.assertEqual([item["is_nan"] for item in records], list(flags))
            self.assertTrue(all(("data_name" in item) == hit for item in records))
            for item in records:
                self.assertEqual(item["dtype"], "torch.float32")
                self.assertEqual(item["shape"], [2])
                self.assertEqual(set(item), {"type", "dtype", "shape", "is_nan"} | ({"data_name"} if hit else set()))
            if hit:
                self.assertEqual([item["data_name"] for item in records], [
                    f"Aten.add.{index - 1}.{io_path}.pt"
                    for io_path in paths
                ])
        scalar = data["Aten.sum.0.forward"]["output"][0]
        self.assertEqual(scalar["shape"], [])
        self.assertIsNone(scalar["is_nan"])
        self.assertNotIn("data_name", scalar)

    def test_nan_check_saved_indices_are_per_scope_and_shared_by_call_tensors(self):
        cases = (
            ("Aten.add", 0, False, None),
            ("Module.layers.0.Block", 0, True, 0),
            ("Aten.add", 1, True, 0),
            ("Module.layers.0.Block", 1, False, None),
            ("Aten.add", 2, True, 1),
            ("Module.layers.0.Block", 2, True, 1),
        )
        paths = ("input.0", "input_kwargs.bias", "output.0", "output.1.aux")
        stats = {}
        for scope, call, hit, _ in cases:
            for path in paths:
                key = f"{scope}.{call}.forward.{path}"
                stats[f"{self.module.NAN_FLAG_PREFIX}{key}"] = {"max": int(hit and path == "output.1.aux")}
                stats[f"{self.module.NAN_STATS_PREFIX}{key}"] = {"dtype": "Float", "shape": [2, 0]}
        dumper = self.make_dumper(task="nan_check", detail=True)
        result = dumper._convert_nan_stats(stats)
        for scope, call, hit, index in cases:
            for path in paths:
                with self.subTest(scope=scope, call=call, path=path):
                    record = result[f"{scope}.{call}.forward.{path}"]
                    self.assertEqual("data_name" in record, hit)
                    if hit:
                        self.assertEqual(record["data_name"], f"{scope}.{index}.{path}.pt")

    def test_nan_check_records_inputs_without_tensor_outputs_without_saving(self):
        dumper = self.make_dumper(task="nan_check", detail=True)
        dumper._tensor_data_dir_path = "nan_tensors"
        inputs = dumper._snapshot_nan_inputs((torch.tensor([float("nan")]),), {}, False)
        dumper._collect_nan_check("scope", None, inputs)
        flags = [call for call in self.aclgraph_dump_stub.acl_stat.call_args_list
                 if not call.args[1].startswith(self.module.NAN_STATS_PREFIX)]
        self.assertEqual([bool(call.args[0]) for call in flags], [True])
        self.assertFalse(bool(self.aclgraph_dump_stub.acl_tensor_save.call_args.args[4]))

    def test_is_collectable_tensor_if_tensor_variants_then_pass(self):
        self.assertFalse(self.module._is_collectable_tensor(torch.empty(2, device="meta")))
        with patch.object(torch.Tensor, "device", new_callable=PropertyMock) as mock_device:
            mock_device.side_effect = RuntimeError("device access failed")
            self.assertFalse(self.module._is_collectable_tensor(torch.randn(2, 3)))
        self.assertTrue(self.module._is_collectable_tensor(torch.ones(2, 3, device="cpu")))
        self.assertFalse(self.module._is_collectable_tensor("not_a_tensor"))

    def test_is_collectable_tensor_if_fake_mode_detected_then_still_checks_tensor_only(self):
        tensor = torch.randn(2, 3)

        with patch.object(self.module, "_detect_fake_mode", return_value=object()) as mock_detect_fake_mode:
            self.assertTrue(self.module._is_collectable_tensor(tensor))

        mock_detect_fake_mode.assert_not_called()

    def test_load_msprobe_config_if_config_and_validations_then_pass(self):
        default_path = os.path.normpath(self.AclGraphDumper._default_config_path())
        self.assertTrue(default_path.endswith(os.path.join("msprobe", "config.json")))

        config = {
            "task": "statistics",
            "dump_path": "./dump_dir",
            "level": "L1",
            "statistics": {"list": ["linear"]},
            "rank": [0],
        }
        with patch.object(self.AclGraphDumper, "_default_config_path", return_value="/tmp/default.json"), \
                patch.object(self.module, "check_and_get_real_path", return_value="/tmp/default.json") as mock_real_path, \
                patch.object(self.module, "load_json", return_value=config):
            task, dump_path, module_list, custom_api, level, rank, slice_info, detail, dump_enable = self.AclGraphDumper._load_msprobe_config(None)

        self.assertEqual((task, dump_path, module_list, custom_api, level, rank, slice_info, detail, dump_enable),
                         ("statistics", "./dump_dir", ["linear"], [], "L1", [0], [], False, True))
        mock_real_path.assert_called_once()

        config = {
            "task": "statistics",
            "dump_path": "./dump_dir",
            "statistics": {"level": "mix"},
        }
        with patch.object(self.module, "check_and_get_real_path", return_value="/tmp/config.json"), \
                patch.object(self.module, "load_json", return_value=config):
            _, _, _, _, level, _, _, _, _ = self.AclGraphDumper._load_msprobe_config("./config.json")
        self.assertEqual(level, "L0")

        with self.assertRaises(TypeError):
            self.AclGraphDumper._load_msprobe_config(123)

        with patch.object(self.module, "check_and_get_real_path", return_value="/tmp/config.json"), \
                patch.object(self.module, "load_json", return_value=[]):
            with self.assertRaises(TypeError):
                self.AclGraphDumper._load_msprobe_config("./config.json")

        with patch.object(self.module, "check_and_get_real_path", return_value="/tmp/config.json"), \
                patch.object(self.module, "load_json", return_value={"task": "statistics", "statistics": []}):
            with self.assertRaises(TypeError):
                self.AclGraphDumper._load_msprobe_config("./config.json")

        with patch.object(self.module, "check_and_get_real_path", return_value="/tmp/config.json"), \
                patch.object(self.module, "load_json", return_value={"task": 1, "dump_path": "./x", "level": "L0"}):
            task, dump_path, module_list, custom_api, level, rank, slice_info, detail, dump_enable = self.AclGraphDumper._load_msprobe_config("./config.json")
        self.assertEqual((task, dump_path, module_list, custom_api, level, rank, slice_info, detail, dump_enable),
                         (1, "./x", [], [], "L0", None, [], False, True))

        with self.assertRaises(TypeError):
            self.AclGraphDumper._validate_dump_path(1)

        with patch.object(self.module, "check_and_get_real_path", return_value="/tmp/dump") as mock_real_path, \
                patch.object(self.module, "create_directory") as mock_create_dir:
            self.assertEqual(self.AclGraphDumper._validate_dump_path("./dump"), "/tmp/dump")
        mock_real_path.assert_called_once()
        mock_create_dir.assert_called_once_with("/tmp/dump")

        self.assertEqual(self.AclGraphDumper._validate_list(None), [])
        with self.assertRaises(TypeError):
            self.AclGraphDumper._validate_list("linear")
        with self.assertRaises(TypeError):
            self.AclGraphDumper._validate_list(["linear", 1])
        self.assertEqual(self.AclGraphDumper._validate_list(["linear"]), ["linear"])

        self.assertEqual(self.AclGraphDumper._validate_custom_api(None), [])
        self.assertEqual(self.AclGraphDumper._validate_custom_api(["pkg.api"]), ["pkg.api"])
        with self.assertRaises(TypeError):
            self.AclGraphDumper._validate_custom_api("pkg.api")
        with self.assertRaises(TypeError):
            self.AclGraphDumper._validate_custom_api(["pkg.api", 1])

        with self.assertRaises(TypeError):
            self.AclGraphDumper._validate_level(1)
        with self.assertRaises(ValueError):
            self.AclGraphDumper._validate_level("L2")
        self.assertEqual(self.AclGraphDumper._validate_level("mix"), "mix")

    def test_resolve_rank_id_if_distributed_paths_then_pass(self):
        with patch.object(self.module.torch, "distributed", None):
            self.assertIsNone(self.AclGraphDumper._resolve_rank_id())

        dist_unavailable = types.SimpleNamespace(is_available=lambda: False, is_initialized=lambda: True)
        with patch.object(self.module.torch, "distributed", dist_unavailable):
            self.assertIsNone(self.AclGraphDumper._resolve_rank_id())

        dist_uninitialized = types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: False)
        with patch.object(self.module.torch, "distributed", dist_uninitialized):
            self.assertIsNone(self.AclGraphDumper._resolve_rank_id())

        dist_failed = types.SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            get_rank=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with patch.object(self.module.torch, "distributed", dist_failed):
            self.assertIsNone(self.AclGraphDumper._resolve_rank_id())

        dist_ok = types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True, get_rank=lambda: "3")
        with patch.object(self.module.torch, "distributed", dist_ok):
            self.assertEqual(self.AclGraphDumper._resolve_rank_id(), 3)

    def test_scope_keyword_and_rank_helpers_if_helper_inputs_then_pass(self):
        dumper = self.make_dumper(keywords=["Linear"], level="mix", rank=[0], rank_id=0)
        self.assertEqual(dumper._module_scope(""), "__root__")
        self.assertEqual(dumper._module_scope_name("", "Model"), "Module.__root__.Model")
        self.assertTrue(dumper._match_list_keywords("module.linear", "other"))
        self.assertTrue(dumper._should_collect_module("linear", "Linear"))
        self.assertTrue(dumper._should_dump_current_rank())
        self.assertTrue(dumper._collect_module_enabled())
        self.assertTrue(dumper._collect_api_enabled())

        dumper.rank = [2]
        self.assertFalse(dumper._should_dump_current_rank())
        dumper.rank = []
        dumper.rank_id = None
        self.assertTrue(dumper._should_dump_current_rank())

        op_name = f"{self.module.Const.ATEN_API_TYPE_PREFIX}.add"
        self.assertFalse(dumper._should_collect_api(op_name))
        dumper.list = ["add"]
        self.assertTrue(dumper._should_collect_api(op_name))
        dumper.list = ["matmul"]
        self.assertFalse(dumper._should_collect_api(op_name))

    def test_op_name_helpers_if_dispatch_funcs_then_pass(self):
        aten_func = FakeFunc("ignored", schema_name="aten::add")
        self.assertEqual(
            self.AclGraphDumper._op_name_from_dispatch_func(aten_func),
            f"{self.module.Const.ATEN_API_TYPE_PREFIX}.add",
        )

        npu_func = FakeFunc("ignored", schema_name="npu::rotary_mul", overloadname="special")
        self.assertEqual(
            self.AclGraphDumper._op_name_from_dispatch_func(npu_func),
            f"{self.module.Const.NPU_API_TYPE_PREFIX}.rotary_mul.special",
        )

        other_func = FakeFunc("custom.op.Tensor")
        self.assertEqual(
            self.AclGraphDumper._op_name_from_dispatch_func(other_func),
            f"{self.module.Const.TORCH_API_TYPE_PREFIX}.custom.op",
        )

        unknown_func = FakeFunc("justone")
        self.assertEqual(
            self.AclGraphDumper._op_name_from_dispatch_func(unknown_func),
            f"{self.module.Const.TORCH_API_TYPE_PREFIX}.unknown.justone",
        )

        self.assertTrue(self.AclGraphDumper._should_skip_dispatch_func(FakeFunc("aten.acl_stat.default")))
        self.assertTrue(self.AclGraphDumper._should_skip_dispatch_func(FakeFunc("aten.acl_save.default")))
        self.assertTrue(
            self.AclGraphDumper._should_skip_dispatch_func(FakeFunc("torch.ops.higher_order.auto_functionalized_v2"))
        )
        self.assertFalse(self.AclGraphDumper._should_skip_dispatch_func(FakeFunc("aten.add.Tensor")))

    def test_dispatch_collecting_guard_if_collection_raises_then_restores_state(self):
        dumper = self.make_dumper()
        self.assertFalse(dumper._is_dispatch_collecting())

        def raise_inside():
            self.assertTrue(dumper._is_dispatch_collecting())
            raise RuntimeError("collect failed")

        with self.assertRaises(RuntimeError):
            dumper._dc(raise_inside)
        self.assertFalse(dumper._is_dispatch_collecting())

    def test_step_rank_dir_and_dtype_helpers_if_helper_inputs_then_pass(self):
        dumper = self.make_dumper(dump_path="./dump", rank_id=None)
        with patch.object(self.module.os, "getpid", return_value=123), \
                patch.object(self.module, "create_directory") as mock_create_dir:
            rank_dir = dumper._step_rank_dir()
        self.assertEqual(rank_dir, os.path.join("./dump", "step0", "pid123"))
        mock_create_dir.assert_called_once_with(rank_dir)

        dtype_map = {
            "Bool": "torch.bool",
            "Byte": "torch.uint8",
            "Char": "torch.int8",
            "Short": "torch.int16",
            "Int": "torch.int32",
            "Long": "torch.int64",
            "Half": "torch.float16",
            "Float": "torch.float32",
            "Double": "torch.float64",
            "BFloat16": "torch.bfloat16",
            "ComplexFloat": "torch.complex64",
            "ComplexDouble": "torch.complex128",
            "ComplexHalf": "torch.complex32",
            "UInt16": "torch.uint16",
            "UInt32": "torch.uint32",
            "UInt64": "torch.uint64",
            "QInt8": "torch.qint8",
            "QUInt8": "torch.quint8",
            "QInt32": "torch.qint32",
            "QUInt4x2": "torch.quint4x2",
            "QUInt2x4": "torch.quint2x4",
            "Bits1x8": "torch.bits1x8",
            "Bits2x4": "torch.bits2x4",
            "Bits4x2": "torch.bits4x2",
            "Bits8": "torch.bits8",
            "Bits16": "torch.bits16",
            "Float8_e5m2": "torch.float8_e5m2",
            "Float8_e4m3fn": "torch.float8_e4m3fn",
            "Float8_e5m2fnuz": "torch.float8_e5m2fnuz",
            "Float8_e4m3fnuz": "torch.float8_e4m3fnuz",
            "Float8_e8m0fnu": "torch.float8_e8m0fnu",
            "Float4_e2m1fn_x2": "torch.float4_e2m1fn_x2",
        }
        for dtype_name, expected in dtype_map.items():
            with self.subTest(dtype=dtype_name):
                self.assertEqual(self.AclGraphDumper._normalize_dtype(dtype_name), expected)
        self.assertEqual(self.AclGraphDumper._normalize_dtype("CustomType"), "CustomType")
        self.assertEqual(self.AclGraphDumper._normalize_dtype("torch.float8_e4m3fn"), "torch.float8_e4m3fn")

    def test_parse_and_convert_stats_to_dump_data_if_stats_inputs_then_pass(self):
        self.assertEqual(self.AclGraphDumper._normalize_l0_op_name("Module.layer.0.forward.1"), "Module.layer.0.forward.1")
        self.assertEqual(
            self.AclGraphDumper._normalize_l0_op_name("Module.layer.Linear.0.forward"),
            "Module.layer.Linear.forward.0",
        )
        self.assertEqual(
            self.AclGraphDumper._normalize_l0_op_name("Module.block.forward.0.forward"),
            "Module.block.forward.forward.0",
        )

        self.assertIsNone(self.AclGraphDumper._parse_stat_key("invalid.key"))
        self.assertEqual(
            self.AclGraphDumper._parse_stat_key("toy.forward.input"),
            ("toy.forward", "input", []),
        )
        self.assertEqual(
            self.AclGraphDumper._parse_stat_key("toy.forward.input_kwargs.kw.arg"),
            ("toy.forward", "input_kwargs", ["kw", "arg"]),
        )
        self.assertIsNone(self.AclGraphDumper._parse_stat_key("toy.forward.unknown"))

        stats = {
            "Module.linear.Linear.forward.input.0": {
                "dtype": "Float",
                "shape": [2, 8],
                "max": 1.0,
                "min": -1.0,
                "mean": 0.0,
                "norm": 2.0,
            },
            "Module.linear.Linear.forward.input_kwargs.bias.0": {
                "dtype": "Half",
                "shape": [2, 8],
                "max": 2.0,
                "min": -2.0,
                "mean": 0.5,
                "norm": 3.0,
            },
            "Module.linear.Linear.forward.output.0": {
                "dtype": "Double",
                "shape": [2, 4],
                "max": 3.0,
                "min": -3.0,
                "mean": 1.5,
                "norm": 4.0,
            },
            "ignored": {"dtype": "Float"},
        }
        dump_data = self.AclGraphDumper._convert_stats_to_dump_data(stats)
        op_entry = dump_data["Module.linear.Linear.forward"]
        self.assertEqual(op_entry[self.module.Const.INPUT_ARGS][0][self.module.Const.DTYPE], "torch.float32")
        self.assertEqual(op_entry[self.module.Const.INPUT_KWARGS]["bias"]["0"][self.module.Const.DTYPE], "torch.float16")
        self.assertEqual(op_entry[self.module.Const.OUTPUT][0][self.module.Const.DTYPE], "torch.float64")

        with self.assertRaises(TypeError):
            self.AclGraphDumper._assign_nested_value({"a": 1}, ["a", "b"], {})

        compressed = self.AclGraphDumper._compress_numeric_tree_to_list({"1": {"0": "x"}, "0": {"0": "y"}})
        self.assertEqual(compressed, [["y"], ["x"]])

    def test_collect_if_forward_start_and_invalid_values_then_pass(self):
        dumper = self.make_dumper()
        valid_tensor = torch.randn(2, 3)
        meta_tensor = torch.empty(1, device="meta")

        with patch.object(self.module, "_is_collectable_tensor", side_effect=lambda tensor: tensor is valid_tensor):
            collected = dumper._collect("scope", "input", [valid_tensor, meta_tensor, "bad"], mark_forward_start=True)

        self.assertTrue(collected)
        self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, 1)
        tag = self.aclgraph_dump_stub.acl_stat.call_args[0][1]
        self.assertEqual(tag, f"scope.input.{self.module.FORWARD_START_MARKER}.0")

        self.aclgraph_dump_stub.acl_stat.reset_mock(side_effect=False)
        self.aclgraph_dump_stub.acl_stat.side_effect = lambda tensor, tag: tensor
        with patch.object(self.module, "_is_collectable_tensor", return_value=False):
            collected = dumper._collect("scope", "output", ["bad", meta_tensor], mark_forward_start=False)
        self.assertFalse(collected)
        self.aclgraph_dump_stub.acl_stat.assert_not_called()

    def test_patch_if_module_inputs_kwargs_outputs_then_pass(self):
        model = KwModel()
        dumper = self.make_dumper(keywords=[], level="L0")
        dumper.start(model)
        x = torch.randn(2, 8)
        bias = torch.randn(2, 8)

        for args, kwargs in (((x,), {"bias": bias}), ((), {"x": x, "bias": bias})):
            with self.subTest(keyword_only=not args):
                self.aclgraph_dump_stub.acl_stat.reset_mock()
                output = model(*args, **kwargs)
                self.assertTrue(torch.equal(output, x + bias))
                tags = [call.args[1] for call in self.aclgraph_dump_stub.acl_stat.call_args_list]
                self.assertEqual(len(tags), 3)
                self.assertEqual(sum(self.module.FORWARD_START_MARKER in tag for tag in tags), 1)
                self.assertEqual(any(".input." in tag for tag in tags), bool(args))
                self.assertTrue(any("input_kwargs" in tag for tag in tags))
                self.assertTrue(any(tag.endswith(".output") or ".output." in tag for tag in tags))

        origin_forward = model._msprobe_aclgraph_origin_forward
        dumper._patch(model)
        self.assertIs(model._msprobe_aclgraph_origin_forward, origin_forward)

    def test_tensor_collects_module_inputs_as_outputs_when_result_has_no_tensor(self):
        class InplaceModel(torch.nn.Module):
            def forward(self, x, *, bias, result):
                x.add_(bias)
                return result

        with tempfile.TemporaryDirectory() as dump_path:
            dumper = self.make_dumper(task="tensor", level="L0", dump_path=dump_path)
            model = InplaceModel()
            dumper.start(model)
            saves = []

            def save(tensor, path, api_name, is_call_start, switch):
                saves.append((Path(path).name.removeprefix(f"{api_name}."), tensor.item(), is_call_start))

            self.aclgraph_dump_stub.acl_tensor_save.side_effect = save
            for result in (None, 7, ()):
                with self.subTest(result=result):
                    saves.clear()
                    x = torch.tensor([1.0])
                    self.assertIs(model(x, bias=torch.tensor([2.0]), result=result), result)
                    expected = [("input.0.pt", 1.0, True), ("input_kwargs.bias.pt", 2.0, False)]
                    expected += [("output.0.pt", 3.0, False), ("output.1.pt", 2.0, False)]
                    self.assertEqual(saves, expected)

    def test_patch_if_l0_and_fake_mode_detected_then_module_collect_still_runs(self):
        model = KwModel()
        dumper = self.make_dumper(keywords=[], level="L0")
        dumper.start(model)
        x = torch.randn(2, 8)
        bias = torch.randn(2, 8)

        with patch.object(self.module, "_detect_fake_mode", return_value=object()) as mock_detect_fake_mode:
            output = model(x, bias=bias)

        self.assertTrue(torch.equal(output, x + bias))
        mock_detect_fake_mode.assert_not_called()
        tags = [call.args[1] for call in self.aclgraph_dump_stub.acl_stat.call_args_list]
        self.assertTrue(any(".input." in tag for tag in tags))
        self.assertTrue(any("input_kwargs" in tag for tag in tags))
        self.assertTrue(any(tag.endswith(".output") or ".output." in tag for tag in tags))

    def test_patch_if_unmatched_modules_then_pass(self):
        model = OnlyRootModel()
        dumper = self.make_dumper(keywords=["linear"], level="L0")

        dumper._patch(model)

        self.assertFalse(hasattr(model, "_msprobe_aclgraph_origin_forward"))

    def test_dispatch_mode_if_skip_and_collecting_guard_then_pass(self):
        if self.module.TorchDispatchMode is None:
            self.skipTest("TorchDispatchMode unavailable")
        dumper = self.make_dumper(level="L1")
        mode = self.module._AclTorchDispatchMode(dumper)
        tensor = torch.randn(2, 3)
        self.assertTrue(mode.supports_higher_order_operators)

        skip_func = FakeFunc("aten.acl_stat.default", result=tensor)
        result = mode.__torch_dispatch__(skip_func, (), args=(tensor,), kwargs={})
        self.assertIs(result, tensor)
        self.assertEqual(len(skip_func.calls), 1)

        higher_order_func = FakeFunc("torch.ops.higher_order.auto_functionalized_v2", result=tensor)
        with patch.object(dumper, "_collect") as mock_collect:
            result = mode.__torch_dispatch__(higher_order_func, (), args=(tensor,), kwargs={})
        self.assertIs(result, tensor)
        mock_collect.assert_not_called()
        self.assertEqual(len(higher_order_func.calls), 1)

        setattr(dumper._tls, "dispatch_collecting", True)
        guarded_func = FakeFunc("aten.add.Tensor", result=tensor)
        with patch.object(dumper, "_collect") as mock_collect:
            result = mode.__torch_dispatch__(guarded_func, (), args=(tensor,), kwargs={})
        self.assertIs(result, tensor)
        mock_collect.assert_not_called()

    def test_dispatch_mode_if_collects_inputs_kwargs_outputs_then_pass(self):
        if self.module.TorchDispatchMode is None:
            self.skipTest("TorchDispatchMode unavailable")
        dumper = self.make_dumper(level="L1")
        mode = self.module._AclTorchDispatchMode(dumper)
        tensor = torch.randn(2, 3)
        func = FakeFunc("aten.add.Tensor", result=tensor)
        collected_calls = []

        def fake_collect(scope, io_name, value, mark_forward_start=False, call_started=None, tensor_entries=None):
            collected_calls.append((scope, io_name, mark_forward_start, value))
            tensors = self.module._iter_tensors(value) if tensor_entries is None else tensor_entries
            if any(True for _ in tensors):
                call_started[0] = True

        cases = (
            ((tensor,), {"alpha": tensor}, ["input", "input_kwargs", "output"], [True, False, False]),
            ((), {"alpha": tensor}, ["input_kwargs", "output"], [True, False]),
            ((None,), {"alpha": tensor}, ["input", "input_kwargs", "output"], [True, True, False]),
            ((None,), {}, ["input", "output"], [True, True]),
        )
        for args, kwargs, io_names, markers in cases:
            with self.subTest(io_names=io_names, markers=markers), \
                    patch.object(dumper, "_collect", side_effect=fake_collect):
                collected_calls.clear()
                result = mode.__torch_dispatch__(func, (), args=args, kwargs=kwargs)
                self.assertIs(result, tensor)
                self.assertEqual([call[1] for call in collected_calls], io_names)
                self.assertEqual([call[2] for call in collected_calls], markers)

    def test_collect_if_dispatch_on_nested_model_then_pass(self):
        model = ToyModel()
        dumper = self.make_dumper(keywords=[], level="mix")
        dumper.start(model)

        with patch.object(self.module, "_is_collectable_tensor", return_value=True):
            _ = model(torch.randn(2, 8))

        tags = [call.args[1] for call in self.aclgraph_dump_stub.acl_stat.call_args_list]
        self.assertTrue(any(tag.startswith("Module.linear.Linear.") for tag in tags))
        if self.module.TorchDispatchMode is not None:
            self.assertTrue(any(tag.startswith(f"{self.module.Const.ATEN_API_TYPE_PREFIX}.") for tag in tags))

    def test_patch_if_l1_then_only_root_module_is_wrapped(self):
        model = ToyModel()
        dumper = self.make_dumper(keywords=[], level="L1")

        dumper._patch(model)

        self.assertTrue(hasattr(model, "_msprobe_aclgraph_origin_forward"))
        for module_name, module in model.named_modules():
            if module_name:
                self.assertFalse(hasattr(module, "_msprobe_aclgraph_origin_forward"))

    def test_module_statistics_are_not_collected_as_apis(self):
        class NestedKwModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = KwModel()

            def forward(self, x, bias=None):
                return self.child(x, bias=bias)

        def statistics(tensor, tag, switch=None):
            values = tensor.float()
            torch.stack((values.amin(), values.amax(), values.mean(), values.norm()))
            return tensor

        for level in ("L0", "L1", "mix"):
            with self.subTest(level=level):
                model = NestedKwModel()
                dumper = self.make_dumper(level=level)
                x = torch.ones(2, 8, dtype=torch.bfloat16)
                bias = torch.full_like(x, 2)
                dumper.start(model)
                with patch.object(self.module, "acl_stat", side_effect=statistics) as collect:
                    output = model(x, bias=bias)
                torch.testing.assert_close(output, x + bias)
                tags = [call.args[1] for call in collect.call_args_list]
                api_tags = [tag for tag in tags if tag.startswith("Aten.")]
                if level == "L0":
                    self.assertFalse(api_tags)
                else:
                    self.assertTrue(api_tags)
                    self.assertTrue(all(tag.startswith("Aten.add.") for tag in api_tags), api_tags)
                module_tags = [tag for tag in tags if tag.startswith("Module.child.KwModel.")]
                if level == "L1":
                    self.assertFalse(module_tags)
                else:
                    self.assertEqual(len(module_tags), 3)
                    self.assertTrue(any(".input_kwargs.bias" in tag for tag in module_tags))
                self.assertFalse(dumper._is_dispatch_collecting())

    def test_register_custom_api_when_function_is_configured_then_collects_indexed_tensors(self):
        target_module_name = "msprobe_custom_api_test_module"
        target_module = types.ModuleType(target_module_name)

        def reshape_and_cache(key, *, value_cache, extras):
            value_cache.add_(key)

        saved_values = []

        def save(tensor, path, api_name, is_call_start, switch):
            saved_values.append(tensor.item())

        self.aclgraph_dump_stub.acl_tensor_save.side_effect = save

        target_module.reshape_and_cache = reshape_and_cache
        dumper = self.make_dumper(task="tensor")
        dumper.custom_api = [f"{target_module_name}.reshape_and_cache"]
        dumper._tensor_data_dir_path = "./tensor_data"
        dumper._running = True

        cache = torch.ones(1)
        extras = {"meta": torch.empty(1, device="meta"), "other": torch.tensor([4.0])}
        with patch.dict(sys.modules, {target_module_name: target_module}):
            dumper.register_custom_api()
            output = target_module.reshape_and_cache(torch.ones(1), value_cache=cache, extras=extras)

        self.assertIsNone(output)
        self.assertTrue(torch.equal(cache, torch.full((1,), 2.0)))
        self.assertEqual(saved_values, [1.0, 1.0, 4.0, 1.0, 2.0, 4.0])
        full_name = f"{target_module_name}.reshape_and_cache"
        calls = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
        self.assertEqual([call.args[2] for call in calls], [full_name] * 6)
        self.assertEqual([call.args[3] for call in calls], [True, False, False, False, False, False])
        self.assertEqual(
            [Path(call.args[1]).name.removeprefix(f"{full_name}.") for call in calls],
            [
                "input.0.pt",
                "input_kwargs.value_cache.pt",
                "input_kwargs.extras.other.pt",
                "output.0.pt",
                "output.1.pt",
                "output.2.pt",
            ],
        )

    def test_register_custom_api_when_methods_share_name_then_distinguishes_full_paths(self):
        target_module_name = "msprobe_custom_api_same_name_test_module"
        target_module = types.ModuleType(target_module_name)

        class BackendA:
            def forward(self, x):
                return x + 1

        class BackendB:
            def forward(self, x):
                return x + 2

        target_module.BackendA = BackendA
        target_module.BackendB = BackendB
        dumper = self.make_dumper(task="tensor")
        name_a = f"{target_module_name}.BackendA.forward"
        name_b = f"{target_module_name}.BackendB.forward"
        dumper.custom_api = [name_a, name_b]
        dumper._tensor_data_dir_path = "./tensor_data"
        dumper._running = True

        with patch.dict(sys.modules, {target_module_name: target_module}):
            dumper.register_custom_api()
            output_a = BackendA().forward(torch.ones(1))
            output_b = BackendB().forward(torch.ones(1))

        self.assertTrue(torch.equal(output_a, torch.full((1,), 2.0)))
        self.assertTrue(torch.equal(output_b, torch.full((1,), 3.0)))
        calls = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
        self.assertEqual([call.args[2] for call in calls], [name_a, name_a, name_b, name_b])
        self.assertEqual([call.args[3] for call in calls], [True, False, True, False])
        paths = [call.args[1] for call in calls]
        self.assertIn(f"./tensor_data/{name_a}.input.1.pt", paths)
        self.assertIn(f"./tensor_data/{name_a}.output.0.pt", paths)
        self.assertIn(f"./tensor_data/{name_b}.input.1.pt", paths)
        self.assertIn(f"./tensor_data/{name_b}.output.0.pt", paths)

    def make_custom_api_dumper(self, *targets, task="nan_check"):
        dumper = self.make_dumper(task=task, level="L0", keywords=["unmatched"])
        dumper.custom_api = list(targets)
        dumper._tensor_data_dir_path = "./tensor_data"
        dumper._prepare_tensor_data_dir = MagicMock()
        return dumper

    def test_nan_check_uses_custom_api_inputs_as_outputs_when_api_returns_none(self):
        module = types.ModuleType("deep_gemm")

        def bf16_gemm_nt(a, b, d):
            d.copy_(a + b)

        bf16_gemm_nt.__module__ = "deep_gemm._C"
        module.bf16_gemm_nt = bf16_gemm_nt
        module._hidden = bf16_gemm_nt
        module.foreign = torch.relu

        dumper = self.make_custom_api_dumper("deep_gemm")
        with patch.dict(sys.modules, {"deep_gemm": module}):
            dumper.start(OnlyRootModel())
            self.assertIs(module._hidden, bf16_gemm_nt)
            self.assertIs(module.foreign, torch.relu)
            out = torch.zeros(1)
            self.assertIsNone(module.bf16_gemm_nt(torch.tensor([float("nan")]), torch.ones(1), d=out))
            self.assertTrue(torch.isnan(out).all())

        calls = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
        scope = "deep_gemm.bf16_gemm_nt"
        self.assertEqual([call.args[2] for call in calls], [scope] * 6)
        self.assertTrue(all(call.args[4].item() for call in calls))
        self.assertEqual(
            [Path(call.args[1]).name.removeprefix(f"{scope}.") for call in calls],
            ["input.0.pt", "input.1.pt", "input_kwargs.d.pt", "output.0.pt", "output.1.pt", "output.2.pt"],
        )
        self.assertTrue(torch.equal(calls[2].args[0], torch.zeros_like(out)))
        self.assertTrue(torch.isnan(calls[5].args[0]).all())

    def test_start_when_custom_api_writes_to_out_then_nan_gate_checks_written_tensor(self):
        module = types.ModuleType("msprobe_custom_nan_test")

        def write(x, *args, out):
            out.copy_(args[0])
            return torch.zeros_like(out)

        module.write = write
        dumper = self.make_custom_api_dumper("msprobe_custom_nan_test.write")
        with patch.dict(sys.modules, {module.__name__: module}):
            dumper.start(OnlyRootModel())
            module.write(torch.tensor([float("nan")]), torch.ones(1), out=torch.zeros(1))
            module.write(torch.ones(1), torch.tensor([float("nan")]), out=torch.zeros(1))

        calls = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
        self.assertEqual([call.args[4].item() for call in calls], [False] * 5 + [True] * 5)
        self.assertTrue(torch.equal(calls[7].args[0], torch.zeros(1)))

    def test_start_when_custom_api_returns_iterable_then_skips_nested_capture(self):
        module = types.ModuleType("msprobe_iterable_output")
        value = torch.full((1,), float("nan"))

        def unpack(x):
            return x + 1

        class Output:
            def __iter__(self):
                yield module.unpack(value)

        output = Output()

        def write(x, *, out):
            out.copy_(x)
            return output

        module.unpack = unpack
        module.write = write
        write_name = f"{module.__name__}.write"
        dumper = self.make_custom_api_dumper(write_name, f"{module.__name__}.unpack")
        with patch.dict(sys.modules, {module.__name__: module}):
            dumper.start(OnlyRootModel())
            out = torch.zeros(1)
            self.assertIs(module.write(value, out=out), output)
            self.assertTrue(torch.isnan(out).all())

        calls = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
        self.assertEqual([call.args[2] for call in calls], [write_name] * 4)
        self.assertTrue(all(bool(call.args[4]) for call in calls))

    def test_start_when_custom_api_selects_function_then_wraps_loaded_aliases(self):
        package = types.ModuleType("msprobe_bare_package")
        package.__path__ = []
        native = types.ModuleType(f"{package.__name__}._C")
        package._C = native
        caller = types.ModuleType("msprobe_bare_api_caller")
        other = types.ModuleType("msprobe_bare_api_other")
        work = torch.distributed.Work()

        def msprobe_compute(a, b, out):
            out.copy_(a + b)
            return work

        msprobe_compute.__module__ = native.__name__
        target = f"{native.__name__}.msprobe_compute"
        saves = self.aclgraph_dump_stub.acl_tensor_save
        modules = {module.__name__: module for module in (package, native, caller, other)}
        with patch.dict(sys.modules, modules):
            for name in ("msprobe_compute", "tile_compute", target):
                with self.subTest(name=name):
                    native.msprobe_compute = package.msprobe_compute = msprobe_compute
                    exec("from msprobe_bare_package import msprobe_compute", vars(caller))
                    exec("from msprobe_bare_package import msprobe_compute as tile_compute", vars(other))
                    saves.reset_mock()
                    dumper = self.make_custom_api_dumper(name)
                    model = OnlyRootModel()
                    dumper.start(model)
                    wrapper = native.msprobe_compute
                    self.assertIsNot(wrapper, msprobe_compute)
                    for binding in (caller.msprobe_compute, other.tile_compute, package.msprobe_compute):
                        self.assertIs(binding, wrapper)
                    dumper.start(model)
                    self.assertIs(other.tile_compute, wrapper)

                    out = torch.zeros(1)
                    self.assertIs(other.tile_compute(torch.full((1,), float("nan")), torch.ones(1), out), work)
                    self.assertTrue(torch.isnan(out).all())
                    caller.msprobe_compute(torch.ones(1), torch.ones(1), torch.zeros(1))
                    self.assertEqual([call.args[2] for call in saves.call_args_list], [target] * 12)
                    self.assertEqual([call.args[4].item() for call in saves.call_args_list], [True] * 6 + [False] * 6)

    def test_register_custom_api_when_bare_name_is_ambiguous_then_raises(self):
        left = types.ModuleType("msprobe_bare_api_left")
        right = types.ModuleType("msprobe_bare_api_right")
        caller = types.ModuleType("msprobe_bare_api_caller")

        def first(x):
            return x + 1

        def second(x):
            return x + 2

        left.msprobe_test_bare_op = first
        right.msprobe_test_bare_op = second
        caller.msprobe_test_bare_op = first
        dumper = self.make_dumper(task="nan_check")
        dumper.custom_api = ["msprobe_test_bare_op"]
        with patch.dict(sys.modules, {m.__name__: m for m in (left, right, caller)}):
            with self.assertRaisesRegex(
                ValueError, r"ambiguous custom_api function.*msprobe_bare_api_left\.msprobe_test_bare_op, "
                r"msprobe_bare_api_right\.msprobe_test_bare_op"
            ):
                dumper.register_custom_api()
            self.assertIs(left.msprobe_test_bare_op, first)
            self.assertIs(right.msprobe_test_bare_op, second)

            dumper.custom_api = [f"{left.__name__}.msprobe_test_bare_op"]
            dumper.register_custom_api()
            self.assertIsNot(left.msprobe_test_bare_op, first)
            self.assertIs(caller.msprobe_test_bare_op, left.msprobe_test_bare_op)
            self.assertIs(right.msprobe_test_bare_op, second)

    def test_register_custom_api_when_called_before_start_then_wraps_future_bindings(self):
        package = types.ModuleType("msprobe_early_api")
        caller = types.ModuleType("msprobe_early_api_caller")
        exec(
            "def norm(x):\n"
            "    return x + 1\n"
            "class Buffer:\n"
            "    def dispatch(self, x):\n"
            "        return x * 2\n",
            vars(package),
        )
        buffer = package.Buffer()
        dumper = self.make_custom_api_dumper(package.__name__)
        saves = self.aclgraph_dump_stub.acl_tensor_save
        x = torch.full((1,), float("nan"))

        with patch.dict(sys.modules, {m.__name__: m for m in (package, caller)}):
            dumper.register_custom_api()
            exec("from msprobe_early_api import norm as tile_norm", vars(caller))
            dispatch = buffer.dispatch
            caller.tile_norm(x)
            dispatch(x)
            saves.assert_not_called()

            dumper.register_custom_api()
            dumper.start(OnlyRootModel())
            self.assertIs(caller.tile_norm, package.norm)
            self.assertIs(dispatch.__func__, buffer.dispatch.__func__)
            caller.tile_norm(x)
            dispatch(x)

        names = [f"{package.__name__}.norm"] * 2 + [f"{package.__name__}.Buffer.dispatch"] * 2
        self.assertEqual([call.args[2] for call in saves.call_args_list], names)
        self.assertTrue(all(bool(call.args[4]) for call in saves.call_args_list))

    def test_start_when_custom_api_targets_instance_classmethod_then_preserves_binding(self):
        module = types.ModuleType("msprobe_buffer_instance")

        class Buffer:
            @classmethod
            def configure(cls, x):
                return x + 1

        module.buffer = Buffer()
        target = f"{module.__name__}.buffer.configure"
        dumper = self.make_custom_api_dumper(target, task="tensor")
        with patch.dict(sys.modules, {module.__name__: module}):
            dumper.start(OnlyRootModel())
            self.assertEqual(module.buffer.configure(torch.ones(1)).item(), 2)
            self.assertEqual(Buffer.configure(torch.ones(1)).item(), 2)

        calls = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
        self.assertEqual([call.args[2] for call in calls], [target] * 2)

    def test_start_when_custom_api_selects_class_then_wraps_inherited_methods(self):
        package = types.ModuleType("deep_ep")
        package.__path__ = []
        buffers = types.ModuleType("deep_ep.buffers")
        package.buffers = buffers

        class NativeBuffer:
            def finish(self, x):
                return x + 2

        class BufferBase(NativeBuffer):
            def dispatch(self, x, *, out):
                out.copy_(x + 1)

        package.ForeignBuffer = NativeBuffer
        foreign_finish = NativeBuffer.finish
        base_dispatch = BufferBase.dispatch
        BufferBase.__module__ = buffers.__name__
        saves = self.aclgraph_dump_stub.acl_tensor_save
        prefix = f"{package.__name__}.EBBuffer"
        for targets in ((package.__name__,), (f"{prefix}.dispatch", prefix)):
            with self.subTest(targets=targets):
                class EBBuffer(BufferBase):
                    def __iter__(self):
                        raise AssertionError("buffer state must not be traversed")

                    def combine(self, x, handle):
                        self.last_handle = handle
                        return x * 2

                EBBuffer.__module__ = buffers.__name__
                package.EBBuffer = buffers.EBBuffer = EBBuffer
                buffer = EBBuffer()
                saves.reset_mock()
                dumper = self.make_custom_api_dumper(*targets)
                with patch.dict(sys.modules, {m.__name__: m for m in (package, buffers)}):
                    dumper.start(OnlyRootModel())
                    out, handle = torch.zeros(1), object()
                    self.assertIsNone(buffer.dispatch(torch.full((1,), float("nan")), out=out))
                    self.assertTrue(torch.isnan(buffer.finish(buffer.combine(out, handle))).all())
                    self.assertIs(buffer.last_handle, handle)
                    self.assertIs(package.EBBuffer, EBBuffer)
                    self.assertIs(NativeBuffer.finish, foreign_finish)
                    self.assertIs(BufferBase.dispatch, base_dispatch)

                calls = saves.call_args_list
                names = [f"{prefix}.dispatch"] * 4 + [f"{prefix}.combine"] * 2 + [f"{prefix}.finish"] * 2
                self.assertEqual([call.args[2] for call in calls], names)
                self.assertTrue(all(bool(call.args[4]) for call in calls))
                self.assertIn(".input.1.pt", calls[0].args[1])

    def test_discover_custom_apis_when_submodule_import_fails_then_skips_it_in_package_scan(self):
        package = types.ModuleType("msprobe_optional_backend")
        discover = self.module.discover_custom_apis
        with tempfile.TemporaryDirectory() as directory:
            package.__path__ = [directory]
            (Path(directory) / "optional.py").write_text(
                "raise RuntimeError('optional backend unavailable')\n", encoding="utf-8"
            )
            (Path(directory) / "working.py").write_text(
                "def run(x):\n    return x + 1\n", encoding="utf-8"
            )
            with patch.dict(sys.modules, {package.__name__: package}), \
                    patch.object(self.module.logger, "warning") as warning:
                with self.assertRaisesRegex(RuntimeError, "optional backend unavailable"):
                    discover([f"{package.__name__}.optional"])

                bindings = discover([package.__name__])
                self.assertEqual(bindings, [(package.working, "run", f"{package.__name__}.working.run")])
                warning.assert_any_call(
                    f"custom_api could not import {package.__name__}.optional: optional backend unavailable"
                )

    def test_discover_custom_apis_when_package_has_lazy_exports_then_finds_available_exports(self):
        package = types.ModuleType("msprobe_lazy_exports")
        exec(
            "__all__ = ['run', 'unavailable']\n"
            "def _run(x):\n"
            "    return x + 1\n"
            "def __getattr__(name):\n"
            "    if name == 'run':\n"
            "        return _run\n"
            "    raise AttributeError(name)\n",
            vars(package),
        )
        with patch.dict(sys.modules, {package.__name__: package}):
            bindings = self.module.discover_custom_apis([package.__name__])
        self.assertEqual(bindings, [(package, "run", f"{package.__name__}.run")])

    def test_start_when_custom_api_wraps_model_methods_then_preserves_parameter_iteration(self):
        package = types.ModuleType("msprobe_parameter_api")
        for task in ("tensor", "nan_check"):
            for select_class in (False, True):
                with self.subTest(task=task, select_class=select_class):
                    class Net(torch.nn.Linear):
                        pass

                    Net.__module__ = package.__name__
                    package.Net = Net
                    model = Net(2, 1)
                    expected = [id(parameter) for parameter in model.parameters()]
                    self.assertEqual(len(expected), 2)

                    target = f"{package.__name__}.Net" if select_class else package.__name__
                    dumper = self.make_custom_api_dumper(target, task=task)
                    with patch.dict(sys.modules, {package.__name__: package}):
                        dumper.start(model)
                        self.assertEqual([id(parameter) for parameter in model.parameters()], expected)

    def test_start_when_export_shadows_submodule_then_wraps_exported_function(self):
        package = "msprobe_same_named_api"
        target = f"{package}.op"
        module_path = f"{package}.kernels"
        dumper = self.make_custom_api_dumper(target, module_path, task="tensor")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / package
            root.mkdir()
            (root / "__init__.py").write_text(
                "from .op import op\n"
                "def __getattr__(name):\n"
                "    if name == 'kernels':\n"
                "        raise RuntimeError('import the kernels module explicitly')\n"
                "    raise AttributeError(name)\n",
                encoding="utf-8",
            )
            (root / "op.py").write_text("def op(x):\n    return x + 1\n", encoding="utf-8")
            (root / "kernels.py").write_text("def run(x):\n    return x + 2\n", encoding="utf-8")
            with patch.object(sys, "path", [directory, *sys.path]), patch.dict(sys.modules):
                dumper.start(OnlyRootModel())
                module = sys.modules[package]
                self.assertEqual(module.op(torch.ones(1)).item(), 2)
                self.assertEqual(module.kernels.run(torch.ones(1)).item(), 3)

        calls = self.aclgraph_dump_stub.acl_tensor_save.call_args_list
        self.assertEqual([call.args[2] for call in calls], [target] * 2 + [f"{module_path}.run"] * 2)

    def test_discover_custom_apis_when_combining_package_and_explicit_targets_then_returns_unique_bindings(self):
        package = types.ModuleType("msprobe_recursive_api")
        native = types.ModuleType(f"{package.__name__}._C")
        group = native.group = types.ModuleType(f"{native.__name__}.group")
        package._C = native
        foreign = package.foreign = types.ModuleType(f"{package.__name__}_extra")
        caller = types.ModuleType("msprobe_recursive_api_caller")
        exec("def run(x): return x\ndef _write(x): return x", vars(group))
        exec("def msprobe_imported_op(x): return x\ndef unrelated(x): return x", vars(foreign))
        run, imported = group.run, foreign.msprobe_imported_op

        with tempfile.TemporaryDirectory() as directory:
            kernels = Path(directory) / "kernels"
            kernels.mkdir()
            (kernels / "__init__.py").touch()
            (kernels / "nested.py").write_text("def run(x): return x\n", encoding="utf-8")
            package.__path__ = [directory]
            leaf_name = f"{package.__name__}.kernels.nested"
            targets = [package.__name__, "msprobe_imported_op", f"{group.__name__}.run", package.__name__]
            with patch.dict(sys.modules, {m.__name__: m for m in (package, foreign, caller)}), \
                    patch.object(torch._C, "_dispatch_get_all_op_names", side_effect=AssertionError):
                exec("from msprobe_recursive_api_extra import msprobe_imported_op", vars(caller))
                self.assertNotIn(leaf_name, sys.modules)
                bindings = self.module.discover_custom_apis(targets)
                leaf = sys.modules[leaf_name]

        imported_path = f"{foreign.__name__}.msprobe_imported_op"
        self.assertCountEqual(
            bindings,
            [
                (foreign, "msprobe_imported_op", imported_path),
                (caller, "msprobe_imported_op", imported_path),
                (group, "run", f"{group.__name__}.run"),
                (group, "_write", f"{group.__name__}._write"),
                (leaf, "run", f"{leaf_name}.run"),
            ],
        )
        self.assertIs(group.run, run)
        self.assertIs(caller.msprobe_imported_op, imported)

    def test_start_when_model_is_on_npu_then_sets_switch_before_patching(self):
        dumper = self.make_dumper(task="tensor", keywords=["layers.0"])
        original_switch = MagicMock(spec=torch.Tensor)
        device_switch = torch.ones(1, dtype=torch.int32)
        original_switch.to.return_value = device_switch
        dumper.switch = original_switch
        model = MagicMock()
        device = types.SimpleNamespace(type="npu", index=1)
        model.parameters.return_value = iter([types.SimpleNamespace(device=device, is_meta=False)])

        def check_switch_before_patch(_model):
            self.assertIs(dumper.switch, device_switch)
            original_switch.to.assert_called_once_with(device)
            self.aclgraph_dump_stub.set_acl_stat_switch.assert_called_once_with(device_switch, dumper.dump_enable)

        with patch.object(dumper, "_prepare_tensor_data_dir"), \
                patch.object(dumper, "_patch", side_effect=check_switch_before_patch), \
                patch.object(dumper, "register_custom_api"):
            dumper.start(model)

        self.assertTrue(dumper._running)

    def test_start_keeps_switch_for_parameterless_or_meta_model(self):
        for model in (OnlyRootModel(), torch.nn.Linear(8, 4, device="meta")):
            with self.subTest(model=type(model).__name__):
                dumper = self.make_dumper()
                original_switch = dumper.switch
                with patch.object(dumper, "_patch"):
                    dumper.start(model)
                self.assertIs(dumper.switch, original_switch)
                self.assertTrue(dumper._running)

    def test_start_preserves_disabled_switch(self):
        dumper = self.make_dumper()
        dumper.switch.zero_()
        dumper.dump_enable = False
        with patch.object(dumper, "_patch"):
            dumper.start(ToyModel())
        self.assertEqual(dumper.switch.item(), 0)
        self.assertFalse(dumper.dump_enable)

    def test_start_when_statistics_configures_custom_api_then_records_each_call(self):
        target_module = types.ModuleType("msprobe_custom_stat_test_module")

        def forward(value, *, bias=0):
            return torch.as_tensor(value) + bias

        target_module.forward = forward
        api_name = f"{target_module.__name__}.forward"
        marker = self.module.FORWARD_START_MARKER

        with tempfile.TemporaryDirectory() as dump_path:
            dumper = self.make_dumper(dump_path=dump_path, level="L0", task="statistics")
            dumper.custom_api = [api_name]
            with patch.dict(sys.modules, {target_module.__name__: target_module}), \
                    patch.object(dumper, "_resolve_rank_id", return_value=0):
                dumper.start(ToyModel())
                first = target_module.forward(torch.tensor([1.0]), bias=torch.tensor([2.0]))
                second = target_module.forward(5.0)

            calls = self.aclgraph_dump_stub.acl_stat.call_args_list
            self.assertEqual(
                [call.args[1] for call in calls],
                [
                    f"{api_name}.input.{marker}.0",
                    f"{api_name}.input_kwargs.bias",
                    f"{api_name}.output.0",
                    f"{api_name}.output.{marker}.0",
                ],
            )
            self.aclgraph_dump_stub.acl_tensor_save.assert_not_called()

            self.aclgraph_dump_stub.get_acl_stat_dict.return_value = {
                f"{api_name}.{index}.forward.output.0": {
                    "dtype": "Float",
                    "shape": list(tensor.shape),
                    "min": tensor.item(),
                    "max": tensor.item(),
                    "mean": tensor.item(),
                    "norm": tensor.item(),
                }
                for index, tensor in enumerate((first, second))
            }
            dumper.step()
            dump = self.module.load_json(os.path.join(dump_path, "step0", "rank0", "dump.json"))

        self.assertEqual(list(dump["data"]), [f"{api_name}.0.forward", f"{api_name}.1.forward"])
        means = [entry["output"][0][self.module.Const.MEAN] for entry in dump["data"].values()]
        self.assertEqual(means, [3.0, 5.0])
        self.assertIsNone(dump["dump_data_dir"])

    def test_synchronize_if_sync_paths_then_pass(self):
        dumper = self.make_dumper()
        with patch.object(self.module, "torch_npu", self.torch_npu_stub), \
                patch.object(self.module.torch.cuda, "is_available", return_value=False), \
                patch.object(self.module.torch.cuda, "synchronize") as mock_cuda_sync:
            dumper._synchronize()
        self.torch_npu_stub.npu.synchronize.assert_called_once()
        mock_cuda_sync.assert_not_called()

        self.torch_npu_stub.npu.synchronize.reset_mock(side_effect=False)
        self.torch_npu_stub.npu.synchronize.side_effect = RuntimeError("npu fail")
        with patch.object(self.module, "torch_npu", self.torch_npu_stub), \
                patch.object(self.module.torch.cuda, "is_available", return_value=True), \
                patch.object(self.module.torch.cuda, "synchronize") as mock_cuda_sync:
            dumper._synchronize()
        mock_cuda_sync.assert_called_once()
        self.torch_npu_stub.npu.synchronize.side_effect = None

        with patch.object(self.module, "torch_npu", None), \
                patch.object(self.module.torch.cuda, "is_available", return_value=False), \
                patch.object(self.module.torch.cuda, "synchronize") as mock_cuda_sync:
            dumper._synchronize()
        mock_cuda_sync.assert_not_called()

    def test_start_and_step_if_runtime_paths_then_pass(self):
        dumper = self.make_dumper(level="mix", rank=[1], rank_id=0)
        with patch.object(dumper, "_resolve_rank_id", return_value=0), \
                patch.object(dumper, "_patch") as mock_patch:
            dumper.start(MagicMock())
        self.assertFalse(dumper._running)
        mock_patch.assert_not_called()
        dumper.step()
        self.aclgraph_dump_stub.get_acl_stat_dict.assert_not_called()

        dumper = self.make_dumper(level="mix", rank=[], rank_id=0)
        with patch.object(dumper, "_resolve_rank_id", return_value=0), \
                patch.object(dumper, "_patch") as mock_patch:
            dumper.start(MagicMock())
        self.assertTrue(dumper._running)
        mock_patch.assert_called_once()

        self.aclgraph_dump_stub.get_acl_stat_dict.return_value = {"toy.forward.input.0": {"dtype": "Float", "shape": []}}
        with patch.object(dumper, "_synchronize") as mock_sync, \
                patch.object(dumper, "_step_rank_dir", return_value="./dump/step0/rank0"), \
                patch.object(self.module, "save_json") as mock_save_json:
            dumper.step(dump=False)
            mock_sync.assert_called_once()
            mock_save_json.assert_not_called()
            self.assertEqual(dumper.step_id, 0)

        stats = {
            "toy.forward.input.0": {
                "dtype": "Float",
                "shape": [2, 8],
                "max": 1.0,
                "min": -1.0,
                "mean": 0.0,
                "norm": 2.0,
            },
            "toy.forward.output.0": {
                "dtype": "Float",
                "shape": [2, 4],
                "max": 2.0,
                "min": -2.0,
                "mean": 0.1,
                "norm": 3.0,
            },
        }
        self.aclgraph_dump_stub.get_acl_stat_dict.return_value = stats
        with patch.object(dumper, "_synchronize"), \
                patch.object(dumper, "_step_rank_dir", return_value="./dump/step0/rank0"), \
                patch.object(self.module, "save_json") as mock_save_json:
            dumper.step()

        save_path, dump_json = mock_save_json.call_args[0][0], mock_save_json.call_args[0][1]
        self.assertEqual(save_path, os.path.join("./dump/step0/rank0", "dump.json"))
        self.assertEqual(dump_json["task"], self.module.Const.STATISTICS)
        self.assertEqual(dump_json["level"], self.module.Const.LEVEL_MIX)
        self.assertEqual(dump_json["framework"], self.module.Const.PT_FRAMEWORK)
        self.assertIn("toy.forward", dump_json["data"])
        self.assertEqual(mock_save_json.call_args.kwargs["indent"], 2)
        self.assertEqual(dumper.step_id, 1)

    def test_disabled_statistics_skips_directories_and_resumes_at_next_step(self):
        dumper = self.make_dumper(task="statistics")
        dumper._running = True
        dumper.dump_enable = False
        with patch.object(dumper, "_refresh_dump_enable"), \
                patch.object(dumper, "_synchronize") as mock_sync, \
                patch.object(dumper, "_step_rank_dir", return_value="./dump/step1/rank0") as mock_dir, \
                patch.object(self.module, "save_json") as mock_save:
            dumper.step()
            mock_sync.assert_not_called()
            self.aclgraph_dump_stub.get_acl_stat_dict.assert_not_called()
            mock_dir.assert_not_called()
            mock_save.assert_not_called()
            self.assertEqual(dumper.step_id, 1)

            dumper.dump_enable = True
            dumper.step()
            mock_dir.assert_called_once()
            self.assertEqual(mock_save.call_args.args[0], "./dump/step1/rank0/dump.json")
            self.assertEqual(dumper.step_id, 2)

    def test_switch_update_applies_to_next_forward_and_keeps_completed_statistics(self):
        dumper = self.make_dumper(task="statistics")
        dumper._running = True
        dumper.dump_enable = False
        def toggle():
            dumper.dump_enable = not dumper.dump_enable
        with patch.object(dumper, "_refresh_dump_enable", side_effect=toggle), \
                patch.object(dumper, "_synchronize") as sync, \
                patch.object(dumper, "_step_rank_dir", return_value="./dump/step1/rank0"), \
                patch.object(self.module, "save_json") as save:
            dumper.step()
            sync.assert_not_called()
            save.assert_not_called()
            self.assertTrue(dumper.dump_enable)
            dumper.step()
            self.assertFalse(dumper.dump_enable)
            sync.assert_called_once()
            save.assert_called_once()
            self.assertEqual(save.call_args.args[0], "./dump/step1/rank0/dump.json")

    def test_step_if_statistics_are_invalid_then_warn_and_save(self):
        dumper = self.make_dumper(level="L1", rank=[], rank_id=0)
        dumper._running = True
        self.aclgraph_dump_stub.get_acl_stat_dict.return_value = {
            "Torch.npu_quant_matmul.forward.input.0": {
                "dtype": "Char",
                "shape": [896, 1152],
                "max": None,
                "min": None,
                "mean": None,
                "norm": None,
            },
            "Torch.npu_quant_matmul.forward.input.1": {
                "dtype": "Float8_e4m3fn",
                "shape": [896, 128],
                "max": None,
                "min": None,
                "mean": None,
                "norm": None,
            },
            "Torch.npu_quant_matmul.forward.input.2": {
                "dtype": "Float4_e2m1fn_x2",
                "shape": [896, 64],
                "max": None,
                "min": None,
                "mean": None,
                "norm": None,
            },
        }

        with patch.object(dumper, "_synchronize"), \
                patch.object(dumper, "_step_rank_dir", return_value="./dump/step0/rank0"), \
                patch.object(self.module, "save_json") as mock_save_json, \
                patch.object(self.module.logger, "warning") as mock_warning:
            dumper.step()

        mock_warning.assert_called_once_with(
            "Invalid statistics detected. Please use tensor mode to collect the affected data."
        )
        saved_records = mock_save_json.call_args[0][1]["data"]["Torch.npu_quant_matmul.forward"][
            self.module.Const.INPUT_ARGS
        ]
        expected_metadata = (
            ("torch.int8", [896, 1152]),
            ("torch.float8_e4m3fn", [896, 128]),
            ("torch.float4_e2m1fn_x2", [896, 64]),
        )
        for saved_record, (expected_dtype, expected_shape) in zip(saved_records, expected_metadata):
            self.assertIsNone(saved_record[self.module.Const.MIN])
            self.assertIsNone(saved_record[self.module.Const.MAX])
            self.assertIsNone(saved_record[self.module.Const.MEAN])
            self.assertIsNone(saved_record[self.module.Const.NORM])
            self.assertEqual(saved_record[self.module.Const.DTYPE], expected_dtype)
            self.assertEqual(saved_record[self.module.Const.SHAPE], expected_shape)

    def test_step_if_int32_int64_statistics_are_valid_then_save_values(self):
        dumper = self.make_dumper(level="L1", rank=[], rank_id=0)
        dumper._running = True
        self.aclgraph_dump_stub.get_acl_stat_dict.return_value = {
            "Torch.index_select.forward.input.0": {
                "dtype": "Int",
                "shape": [2, 4],
                "max": 7.0,
                "min": 0.0,
                "mean": 3.5,
                "norm": 11.832159,
            },
            "Torch.index_select.forward.input.1": {
                "dtype": "Long",
                "shape": [4],
                "max": 6.0,
                "min": 0.0,
                "mean": 3.0,
                "norm": 7.483315,
            },
        }

        with patch.object(dumper, "_synchronize"), \
                patch.object(dumper, "_step_rank_dir", return_value="./dump/step0/rank0"), \
                patch.object(self.module, "save_json") as mock_save_json, \
                patch.object(self.module.logger, "warning") as mock_warning:
            dumper.step()

        mock_warning.assert_not_called()
        saved_records = mock_save_json.call_args[0][1]["data"]["Torch.index_select.forward"][
            self.module.Const.INPUT_ARGS
        ]
        self.assertEqual(saved_records[0][self.module.Const.DTYPE], "torch.int32")
        self.assertEqual(saved_records[0][self.module.Const.SHAPE], [2, 4])
        self.assertEqual(saved_records[0][self.module.Const.MAX], 7.0)
        self.assertEqual(saved_records[0][self.module.Const.MEAN], 3.5)
        self.assertEqual(saved_records[1][self.module.Const.DTYPE], "torch.int64")
        self.assertEqual(saved_records[1][self.module.Const.SHAPE], [4])
        self.assertEqual(saved_records[1][self.module.Const.MIN], 0.0)
        self.assertEqual(saved_records[1][self.module.Const.NORM], 7.483315)

    def test_collect_with_slice_matched(self):
        """TC-201: tensor 第0维匹配 total 时切片，acl_stat 接收切片后数据"""
        slice_info = [{"dim": 0, "size": 100, "begin": 0, "end": 50}]
        dumper = self.make_dumper(slice_info=slice_info)
        tensor = torch.arange(300).reshape(100, 3)
        with patch.object(self.module, "_is_collectable_tensor", return_value=True):
            dumper._collect("scope", "input", [tensor])
        self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, 1)
        stat_tensor = self.aclgraph_dump_stub.acl_stat.call_args[0][0]
        self.assertEqual(stat_tensor.shape, (50, 3))
        torch.testing.assert_close(stat_tensor, tensor[0:50])

    def test_collect_with_slice_not_matched(self):
        """TC-202: tensor 第0维不匹配 total 时不切片"""
        slice_info = [{"dim": 0, "size": 100, "begin": 0, "end": 50}]
        dumper = self.make_dumper(slice_info=slice_info)
        tensor = torch.randn(200, 3)
        with patch.object(self.module, "_is_collectable_tensor", return_value=True):
            dumper._collect("scope", "input", [tensor])
        self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, 1)
        stat_tensor = self.aclgraph_dump_stub.acl_stat.call_args[0][0]
        self.assertEqual(stat_tensor.shape, (200, 3))
        torch.testing.assert_close(stat_tensor, tensor)

    def test_collect_slice_with_dim1(self):
        """TC-203: 在 dim1 上切片"""
        slice_info = [{"dim": 1, "size": 3, "begin": 0, "end": 2}]
        dumper = self.make_dumper(slice_info=slice_info)
        tensor = torch.arange(300).reshape(100, 3)
        with patch.object(self.module, "_is_collectable_tensor", return_value=True):
            dumper._collect("scope", "input", [tensor])
        self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, 1)
        stat_tensor = self.aclgraph_dump_stub.acl_stat.call_args[0][0]
        self.assertEqual(stat_tensor.shape, (100, 2))
        torch.testing.assert_close(stat_tensor, tensor[:, 0:2])

    def test_collect_slice_multi_dim(self):
        """TC-204: 多维度同时切片"""
        slice_info = [
            {"dim": 0, "size": 100, "begin": 0, "end": 50},
            {"dim": 1, "size": 3, "begin": 0, "end": 2},
        ]
        dumper = self.make_dumper(slice_info=slice_info)
        tensor = torch.arange(600).reshape(100, 3, 2)
        with patch.object(self.module, "_is_collectable_tensor", return_value=True):
            dumper._collect("scope", "input", [tensor])
        self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, 1)
        stat_tensor = self.aclgraph_dump_stub.acl_stat.call_args[0][0]
        self.assertEqual(stat_tensor.shape, (50, 2, 2))
        torch.testing.assert_close(stat_tensor, tensor[0:50, 0:2])

    def test_collect_slice_with_partial_range(self):
        """TC-205: 部分范围切片 [10:60]"""
        slice_info = [{"dim": 0, "size": 100, "begin": 10, "end": 60}]
        dumper = self.make_dumper(slice_info=slice_info)
        tensor = torch.arange(300).reshape(100, 3)
        with patch.object(self.module, "_is_collectable_tensor", return_value=True):
            dumper._collect("scope", "input", [tensor])
        self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, 1)
        stat_tensor = self.aclgraph_dump_stub.acl_stat.call_args[0][0]
        self.assertEqual(stat_tensor.shape, (50, 3))
        torch.testing.assert_close(stat_tensor, tensor[10:60])

    def test_collect_slice_with_zero_dim_tensor(self):
        """TC-206: 0维 tensor 不切片"""
        slice_info = [{"dim": 0, "size": 100, "begin": 0, "end": 50}]
        dumper = self.make_dumper(slice_info=slice_info)
        tensor = torch.tensor(42)
        with patch.object(self.module, "_is_collectable_tensor", return_value=True):
            dumper._collect("scope", "input", [tensor])
        self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, 1)
        stat_tensor = self.aclgraph_dump_stub.acl_stat.call_args[0][0]
        self.assertEqual(stat_tensor.shape, ())
        self.assertEqual(stat_tensor.item(), 42)

    def test_collect_without_slice_info(self):
        """未配置 slice_info 时正常采集不切片"""
        dumper = self.make_dumper(slice_info=None)
        self.assertEqual(dumper.slice_info, [])
        tensor = torch.randn(100, 3)
        with patch.object(self.module, "_is_collectable_tensor", return_value=True):
            dumper._collect("scope", "input", [tensor])
        self.assertEqual(self.aclgraph_dump_stub.acl_stat.call_count, 1)
        stat_tensor = self.aclgraph_dump_stub.acl_stat.call_args[0][0]
        self.assertEqual(stat_tensor.shape, (100, 3))

    def test_load_msprobe_config_returns_slice_info(self):
        """EC-201: _load_msprobe_config 正确返回 slice 配置"""
        config = {
            "task": "statistics",
            "dump_path": "./dump_dir",
            "level": "L1",
            "statistics": {
                "list": ["linear"],
                "slice": [{"dim": 0, "size": 100, "begin": 0, "end": 50}],
            },
            "rank": [0],
        }
        with patch.object(self.AclGraphDumper, "_default_config_path", return_value="/tmp/default.json"), \
                patch.object(self.module, "check_and_get_real_path", return_value="/tmp/default.json"), \
                patch.object(self.module, "load_json", return_value=config):
            _, _, _, _, _, _, slice_info, _, _ = self.AclGraphDumper._load_msprobe_config(None)
        self.assertEqual(slice_info, [{"dim": 0, "size": 100, "begin": 0, "end": 50}])

    def test_load_msprobe_config_without_slice_info(self):
        """EC-202: _load_msprobe_config 无 slice 配置时返回空 list"""
        config = {
            "task": "statistics",
            "dump_path": "./dump_dir",
            "level": "L1",
            "statistics": {"list": ["linear"]},
            "rank": [0],
        }
        with patch.object(self.AclGraphDumper, "_default_config_path", return_value="/tmp/default.json"), \
                patch.object(self.module, "check_and_get_real_path", return_value="/tmp/default.json"), \
                patch.object(self.module, "load_json", return_value=config):
            _, _, _, _, _, _, slice_info, _, _ = self.AclGraphDumper._load_msprobe_config(None)
        self.assertEqual(slice_info, [])

    def test_load_msprobe_config_with_invalid_slice_info(self):
        """EC-203: _load_msprobe_config 遇到非法 slice 时抛出异常"""
        config = {
            "task": "statistics",
            "dump_path": "./dump_dir",
            "level": "L1",
            "statistics": {
                "list": ["linear"],
                "slice": [{"dim": 0, "size": -1, "begin": 0, "end": 0}],
            },
            "rank": [0],
        }
        with patch.object(self.AclGraphDumper, "_default_config_path", return_value="/tmp/default.json"), \
                patch.object(self.module, "check_and_get_real_path", return_value="/tmp/default.json"), \
                patch.object(self.module, "load_json", return_value=config):
            with self.assertRaises(Exception):
                self.AclGraphDumper._load_msprobe_config(None)


class TestAclGraphDumpApi(unittest.TestCase):
    def setUp(self):
        pytorch_pkg_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python", "msprobe", "pytorch")
        )
        self.module, self.fake_ops, self.modules_patcher, self.ops_patcher = _load_aclgraph_dump_api_module(
            pytorch_pkg_dir
        )

    def tearDown(self):
        sys.modules.pop("msprobe.pytorch.aclgraph_dump", None)
        self.ops_patcher.stop()
        self.modules_patcher.stop()

    def test_acl_save_makes_mixed_qkv_split_contiguous(self):
        qkv_size, z_size = 8, 2
        mixed_qkvz = torch.arange(2 * (qkv_size + z_size), dtype=torch.bfloat16).reshape(
            2, qkv_size + z_size
        )
        mixed_qkv, _ = mixed_qkvz.split([qkv_size, z_size], dim=-1)
        self.assertFalse(mixed_qkv.is_contiguous())

        self.module.acl_save(mixed_qkv, "mixed_qkv.pt")

        call = self.fake_ops.acl_save.call_args
        saved_tensor = call.args[0]
        self.assertTrue(saved_tensor.is_contiguous())
        self.assertTrue(torch.equal(saved_tensor, mixed_qkv))
        self.assertEqual(call.args[1], "mixed_qkv.pt")

    def test_acl_save_reuses_contiguous_tensor(self):
        tensor = torch.arange(12).reshape(3, 4)

        result = self.module.acl_save(tensor, "tensor.pt")

        self.assertIs(self.fake_ops.acl_save.call_args.args[0], tensor)
        self.assertIs(result, tensor)


    def test_acl_tensor_save_makes_tensor_contiguous_and_forwards_arguments(self):
        tensor = torch.arange(24).reshape(4, 6)[:, :4]
        switch = torch.tensor(True)

        result = self.module.acl_tensor_save(tensor, "tensor.pt", "linear", True, switch)

        call = self.fake_ops.acl_tensor_save.call_args
        saved_tensor = call.args[0]
        self.assertTrue(saved_tensor.is_contiguous())
        self.assertTrue(torch.equal(saved_tensor, tensor))
        self.assertEqual(call.args[1:], ("tensor.pt", "linear", True, switch))
        self.assertIs(result, saved_tensor)

    def test_acl_stat_defers_statistics_until_callback(self):
        tensor = torch.arange(8, dtype=torch.int32)
        switch = torch.tensor(True)

        with patch.object(torch, "amin", side_effect=AssertionError("statistics ran during capture")), \
                patch.object(torch, "stack", side_effect=AssertionError("stack ran during capture")):
            result = self.module.acl_stat(tensor, "linear.input.0", switch)

        call = self.fake_ops.acl_stat.call_args
        self.assertIs(call.args[0], tensor)
        self.assertIsNone(call.args[1])
        self.assertEqual(call.args[2:], ("linear.input.0", switch))
        self.assertIs(result, tensor)

    def test_acl_stat_preserves_noncontiguous_input_without_copy(self):
        tensor = torch.arange(24).reshape(4, 6)[:, :4]

        result = self.module.acl_stat(tensor, "linear.input.0")

        call = self.fake_ops.acl_stat.call_args
        self.assertIs(call.args[0], tensor)
        self.assertFalse(call.args[0].is_contiguous())
        torch.testing.assert_close(call.args[0], tensor)
        self.assertIsNone(call.args[1])
        self.assertIs(result, tensor)

    def test_acl_stat_forwards_low_precision_without_reductions(self):
        tensors = [torch.arange(8, dtype=torch.int8), torch.arange(8, dtype=torch.uint8)]
        for dtype_name in ("float8_e4m3fn", "float8_e5m2", "float4_e2m1fn_x2"):
            dtype = getattr(torch, dtype_name, None)
            if dtype is not None:
                tensors.append(torch.zeros(8, dtype=torch.uint8).view(dtype))
        for tensor in tensors:
            with self.subTest(dtype=tensor.dtype):
                result = self.module.acl_stat(tensor, "linear.input.0")

                call = self.fake_ops.acl_stat.call_args
                self.assertIs(call.args[0], tensor)
                self.assertIsNone(call.args[1])
                self.assertEqual(call.args[2:], ("linear.input.0", None))
                self.assertIs(result, tensor)


if __name__ == "__main__":
    unittest.main()
