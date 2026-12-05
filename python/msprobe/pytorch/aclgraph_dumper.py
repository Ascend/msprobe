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
import inspect
import os
import re
import shutil
import threading
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from types import ClassMethodDescriptorType

import torch

from msprobe.pytorch.aclgraph_dump import (
    acl_stat,
    acl_tensor_save,
    get_acl_stat_dict,
    set_acl_stat_switch,
)
from msprobe.pytorch.common.api_discovery import discover_custom_apis
from msprobe.pytorch.common.log import logger
from msprobe.core.common.const import Const, FileCheckConst
from msprobe.core.common.file_utils import (
    create_directory,
    check_and_get_real_path,
    save_json,
    load_json,
    get_file_sha256,
)
from msprobe.core.common.utils import get_real_step_or_rank, check_slice_info, slice_by_config

try:
    import torch_npu
except Exception:
    torch_npu = None

try:
    from torch.utils._python_dispatch import TorchDispatchMode
except Exception:
    TorchDispatchMode = None

try:
    from torch._guards import active_fake_mode as _active_fake_mode
    from torch._guards import detect_fake_mode as _detect_fake_mode
except Exception:
    _active_fake_mode = None
    _detect_fake_mode = None


FORWARD_START_MARKER = "__msprobe_fwd_start__"
NAN_FLAG_PREFIX = "__msprobe_nan__."
NAN_STATS_PREFIX = "__msprobe_nan_stats__."


def _iter_tensors(value, prefix=""):
    if isinstance(value, torch.Tensor):
        yield prefix or "0", value
        return
    if isinstance(value, dict):
        for key, sub in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from _iter_tensors(sub, next_prefix)
        return
    # Traversing a single-pass iterator would consume data owned by the caller.
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray, Iterator)):
        for idx, sub in enumerate(value):
            next_prefix = f"{prefix}.{idx}" if prefix else str(idx)
            yield from _iter_tensors(sub, next_prefix)


def _in_fake_mode(inputs):
    active_fake_mode = None
    if _active_fake_mode is not None:
        try:
            active_fake_mode = _active_fake_mode()
        except Exception:
            active_fake_mode = None
        if active_fake_mode is not None:
            return True
    if _detect_fake_mode is None:
        return False
    try:
        return _detect_fake_mode(inputs) is not None
    except Exception:
        return False


def _is_collectable_tensor(tensor):
    if not isinstance(tensor, torch.Tensor):
        return False
    if getattr(tensor, "is_meta", False):
        return False
    try:
        _ = tensor.device
    except Exception:
        return False
    return True


def _outputs_with_writes(output, args, kwargs, writes):
    if not writes:
        return output
    seen = {id(tensor) for _, tensor in _iter_tensors(output)}
    written_outputs = []
    for index, name in writes:
        value = args[index] if index is not None and index < len(args) else kwargs.get(name)
        for _, tensor in _iter_tensors(value):
            if id(tensor) not in seen:
                written_outputs.append(tensor)
                seen.add(id(tensor))
    if not written_outputs:
        return output
    return tuple(written_outputs) if output is None else (output, *written_outputs)


if TorchDispatchMode is not None:

    class _AclTorchDispatchMode(TorchDispatchMode):
        supports_higher_order_operators = True

        def __init__(self, dumper):
            super().__init__()
            self._dumper = dumper

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs if kwargs is not None else {}
            dumper = self._dumper
            if (
                dumper._is_dispatch_collecting()
                or _in_fake_mode((args, kwargs))
                or dumper._should_skip_dispatch_func(func)
            ):
                return func(*args, **kwargs)

            op_name = dumper._op_name_from_dispatch_func(func)
            if not dumper._should_collect_api(op_name):
                return func(*args, **kwargs)

            schema = None
            if dumper.task == Const.NAN_CHECK:
                if "empty" in op_name:
                    return func(*args, **kwargs)
                schema = getattr(func, "_schema", None)
                nan_inputs = dumper._dc(
                    dumper._snapshot_nan_inputs, args, kwargs, schema is not None and schema.is_mutable
                )

            call_started = [False]
            started = False
            if dumper.task != Const.NAN_CHECK:
                for io_name, value in (("input", args), ("input_kwargs", kwargs)):
                    if not value:
                        continue
                    collected = dumper._dc(
                        dumper._collect,
                        op_name,
                        io_name,
                        value,
                        mark_forward_start=not started,
                        call_started=call_started,
                    )
                    started = started or collected

            output = func(*args, **kwargs)

            collected_output = output
            if schema is not None:
                seen = {id(tensor) for _, tensor in _iter_tensors(output)}
                written_outputs = []
                for index, arg in enumerate(schema.arguments):
                    if arg.alias_info is None or not arg.alias_info.is_write:
                        continue
                    value = args[index] if index < len(args) else kwargs.get(arg.name)
                    for _, tensor in _iter_tensors(value):
                        if id(tensor) not in seen:
                            written_outputs.append(tensor)
                            seen.add(id(tensor))
                if written_outputs:
                    collected_output = tuple(written_outputs) if output is None else (output, *written_outputs)
            if dumper.task == Const.NAN_CHECK:
                dumper._dc(dumper._collect_nan_check, op_name, collected_output, nan_inputs)
                return output
            dumper._dc(
                dumper._collect,
                op_name,
                "output",
                collected_output,
                mark_forward_start=not started,
                call_started=call_started,
            )
            return output


class AclGraphDumper:
    def __init__(self, config_path=None):
        self.config_path = self._resolve_config_path(config_path)
        self._config_signature = self._get_config_signature(self.config_path)
        (
            config_task,
            config_dump_path,
            config_list,
            config_custom_api,
            config_level,
            config_rank,
            config_slice_info,
            detail,
            dump_enable,
        ) = self._load_msprobe_config(self.config_path)
        self.task = self._validate_task(config_task)
        self.dump_tensor = self.task in (Const.TENSOR, Const.NAN_CHECK)
        self.detail = self.task == Const.NAN_CHECK and detail
        self.dump_enable = self._validate_dump_enable(dump_enable)
        self.dump_path = self._validate_dump_path(
            config_dump_path, create=self.task != Const.STATISTICS or self.dump_enable
        )
        self.list = self._validate_list(config_list)
        self.custom_api = self._validate_custom_api(config_custom_api)
        self.level = self._validate_level(config_level)
        self.rank = get_real_step_or_rank(config_rank, Const.RANK)
        self.rank_id = self._resolve_rank_id()
        self.slice_info = config_slice_info
        self.switch = torch.tensor([int(self.dump_enable)], dtype=torch.int32)
        self.step_id = 0
        self._running = False
        self._tls = threading.local()
        self._tensor_data_dir_path = None

    @staticmethod
    def _default_config_path():
        cur_dir = os.path.dirname(os.path.realpath(__file__))
        return os.path.join(cur_dir, "..", "config.json")

    @staticmethod
    def _resolve_config_path(config_path):
        if config_path is None:
            config_path = AclGraphDumper._default_config_path()
        if not isinstance(config_path, str):
            raise TypeError("config_path must be a string")
        return check_and_get_real_path(config_path, FileCheckConst.READ_ABLE, must_exist=True)

    @staticmethod
    def _get_config_signature(config_path):
        info = os.stat(config_path)
        return info.st_mtime_ns, info.st_size, get_file_sha256(config_path)

    @staticmethod
    def _load_msprobe_config(config_path):
        config_path = AclGraphDumper._resolve_config_path(config_path)
        json_config = load_json(config_path)
        if not isinstance(json_config, dict):
            raise TypeError("config must be a dict")
        task = json_config.get("task", Const.STATISTICS)
        task_config = json_config.get(task, {}) if isinstance(task, str) else {}
        if not isinstance(task_config, dict):
            raise TypeError(f"task config for {task} must be a dict")
        level = json_config.get("level", Const.LEVEL_L0)
        slice_info = task_config.get("slice", [])
        check_slice_info(slice_info)
        detail = False
        if task == Const.NAN_CHECK:
            detail = task_config.get("detail", True)
            if not isinstance(detail, bool):
                raise TypeError("nan_check.detail must be a boolean")
            if task_config.get("check_mode", Const.NAN_CHECK_MODE_ISNAN) != Const.NAN_CHECK_MODE_ISNAN:
                raise ValueError("ACLGraph nan_check only supports check_mode=isnan")
        return (
            task,
            json_config.get("dump_path"),
            task_config.get("list", []),
            task_config.get("custom_api", []),
            level,
            json_config.get(Const.RANK),
            slice_info,
            detail,
            json_config.get("dump_enable", True),
        )

    @staticmethod
    def _validate_dump_path(dump_path, create=True):
        if not isinstance(dump_path, str):
            raise TypeError("dump_path must be a string")
        dump_path = check_and_get_real_path(dump_path, FileCheckConst.WRITE_ABLE, must_exist=False)
        if create:
            create_directory(dump_path)
        return dump_path

    @staticmethod
    def _validate_task(task):
        if task not in (Const.STATISTICS, Const.TENSOR, Const.NAN_CHECK):
            raise ValueError(f"task must be one of {[Const.STATISTICS, Const.TENSOR, Const.NAN_CHECK]}")
        return task

    @staticmethod
    def _validate_dump_enable(value):
        if not isinstance(value, bool):
            raise TypeError("dump_enable must be a boolean")
        return value

    def _switch_for_tensor(self, tensor):
        if self.switch.device != tensor.device:
            self.switch = self.switch.to(tensor.device)
        return self.switch

    def _refresh_dump_enable(self):
        try:
            signature = self._get_config_signature(self.config_path)
        except OSError:
            return
        if signature == self._config_signature:
            return
        self._config_signature = signature
        *_, value = self._load_msprobe_config(self.config_path)
        self.dump_enable = self._validate_dump_enable(value)
        self.switch.fill_(int(self.dump_enable))
        if self.switch.device.type == "npu":
            set_acl_stat_switch(self.switch, self.dump_enable)

    @staticmethod
    def _validate_list(keywords):
        if keywords is None:
            return []
        if not isinstance(keywords, list):
            raise TypeError("list must be a list[str]")
        for keyword in keywords:
            if not isinstance(keyword, str):
                raise TypeError("list must be a list[str]")
        return keywords

    @staticmethod
    def _validate_custom_api(custom_api):
        if custom_api is None:
            return []
        if not isinstance(custom_api, list) or not all(isinstance(item, str) and item for item in custom_api):
            raise TypeError("custom_api must be a list[str]")
        return custom_api

    @staticmethod
    def _validate_level(level):
        if not isinstance(level, str):
            raise TypeError("level must be a string")
        valid_levels = {Const.LEVEL_L0, Const.LEVEL_L1, Const.LEVEL_MIX}
        if level not in valid_levels:
            raise ValueError(f"level must be one of {sorted(valid_levels)}")
        return level

    @staticmethod
    def _resolve_rank_id():
        dist = getattr(torch, "distributed", None)
        if dist is None or not dist.is_available() or not dist.is_initialized():
            return None
        try:
            return int(dist.get_rank())
        except Exception:
            return None

    def _step_rank_dir(self):
        path = os.path.join(self.dump_path, f"step{self.step_id}", self._rank_dir_name())
        create_directory(path)
        return path

    def _rank_dir_name(self):
        return f"rank{self.rank_id}" if self.rank_id is not None else f"pid{os.getpid()}"

    def _tensor_data_dir(self):
        return os.path.join(self.dump_path, Const.DUMP_TENSOR_DATA, self._rank_dir_name())

    def _step_tensor_data_dir(self):
        return os.path.join(self.dump_path, f"step{self.step_id}", self._rank_dir_name(), Const.DUMP_TENSOR_DATA)

    def _prepare_tensor_data_dir(self):
        self._tensor_data_dir_path = self._tensor_data_dir()
        create_directory(self._tensor_data_dir_path)

    def _archive_tensor_data_dir(self):
        tensor_names = os.listdir(self._tensor_data_dir_path)
        if not tensor_names:
            self.step_id += 1
            return
        destination = self._step_tensor_data_dir()
        create_directory(destination)
        for name in tensor_names:
            shutil.move(
                os.path.join(self._tensor_data_dir_path, name),
                os.path.join(destination, name),
            )
        self.step_id += 1

    @staticmethod
    def _safe_file_stem(tag):
        safe = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
        return "".join(ch if ch in safe else "_" for ch in tag)

    def _tensor_save_path(self, tag):
        return os.path.join(self._tensor_data_dir_path, f"{self._safe_file_stem(tag)}{Const.PT_SUFFIX}")

    def _module_scope(self, module_name):
        return module_name if module_name else "__root__"

    def _module_scope_name(self, module_name, module_class_name=None):
        scope_name = self._module_scope(module_name)
        if module_class_name:
            return f"Module.{scope_name}.{module_class_name}"
        return f"Module.{scope_name}"

    def _match_list_keywords(self, *candidates):
        if not self.list:
            return True
        normalized = [candidate.casefold() for candidate in candidates if isinstance(candidate, str)]
        return any(keyword.casefold() in candidate for keyword in self.list for candidate in normalized)

    def _should_collect_module(self, module_name, module_class_name):
        module_scope = self._module_scope(module_name)
        return self._match_list_keywords(
            module_name,
            module_scope,
            f"Module.{module_scope}",
            self._module_scope_name(module_name, module_class_name),
        )

    def _should_dump_current_rank(self):
        if not self.rank or self.rank_id is None:
            return True
        return self.rank_id in self.rank

    def _collect_module_enabled(self):
        return self.level in (Const.LEVEL_L0, Const.LEVEL_MIX)

    def _collect_api_enabled(self):
        return self.level in (Const.LEVEL_L1, Const.LEVEL_MIX)

    @staticmethod
    def _op_name_from_dispatch_func(func):
        schema = getattr(func, "_schema", None)
        schema_name = getattr(schema, "name", None)
        overload = getattr(func, "overloadname", None)
        if isinstance(schema_name, str) and "::" in schema_name:
            namespace, op_name = schema_name.split("::", 1)
        else:
            func_text = str(func)
            func_parts = func_text.split(".")
            if len(func_parts) >= 2:
                namespace, op_name = func_parts[0], func_parts[1]
                overload = overload or (func_parts[2] if len(func_parts) > 2 else None)
            else:
                namespace, op_name = "unknown", func_text

        if namespace == "aten":
            prefix = Const.ATEN_API_TYPE_PREFIX
            base = f"{prefix}.{op_name}"
        elif namespace == "npu":
            prefix = Const.NPU_API_TYPE_PREFIX
            base = f"{prefix}.{op_name}"
        else:
            prefix = Const.TORCH_API_TYPE_PREFIX
            base = f"{prefix}.{namespace}.{op_name}"

        if overload and overload != "default":
            base = f"{base}.{overload}"
        return base

    @staticmethod
    def _should_skip_dispatch_func(func):
        func_text = str(func)
        return (
            "acl_stat" in func_text
            or "acl_save" in func_text
            or "acl_tensor_save" in func_text
            or "higher_order." in func_text
        )

    def _tls_get(self, key, default):
        if not hasattr(self._tls, key):
            setattr(self._tls, key, default)
        return getattr(self._tls, key)

    def _is_dispatch_collecting(self):
        return self._tls_get("dispatch_collecting", False)

    def _dc(self, fn, *args, **kwargs):
        # Mark host-side collection so acl_stat-triggered dispatch does not recurse back into collection.
        previous = self._is_dispatch_collecting()
        setattr(self._tls, "dispatch_collecting", True)
        try:
            return fn(*args, **kwargs)
        finally:
            setattr(self._tls, "dispatch_collecting", previous)

    def _should_collect_api(self, op_name):
        return self._match_list_keywords(op_name)

    @staticmethod
    def _normalize_dtype(dtype):
        # Keys are the ScalarType names produced by c10::toString() on the C++ side.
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
        return dtype_map.get(dtype, dtype)

    @classmethod
    def _build_tensor_record(cls, record):
        result = {
            Const.TYPE: Const.TENSOR_TYPE,
            Const.DTYPE: cls._normalize_dtype(record.get("dtype")),
            Const.SHAPE: record.get("shape"),
        }
        if Const.IS_NAN in record:
            result[Const.IS_NAN] = record[Const.IS_NAN]
            if record.get("data_name"):
                result["data_name"] = record["data_name"]
        else:
            result.update(
                {
                    Const.MAX: record.get("max"),
                    Const.MIN: record.get("min"),
                    Const.MEAN: record.get("mean"),
                    Const.NORM: record.get("norm"),
                }
            )
        return result

    @classmethod
    def _assign_nested_value(cls, container, path_parts, value):
        current = container
        for idx, part in enumerate(path_parts):
            is_last = idx == len(path_parts) - 1
            if not isinstance(current, dict):
                raise TypeError(f"Expected dict when assigning key path, got {type(current)}")
            if is_last:
                current[part] = value
                return
            if part not in current or current[part] is None:
                current[part] = {}
            current = current[part]

    @classmethod
    def _compress_numeric_tree_to_list(cls, value):
        if isinstance(value, dict):
            converted = {key: cls._compress_numeric_tree_to_list(sub) for key, sub in value.items()}
            keys = list(converted.keys())
            if keys and all(part.isdigit() for part in keys):
                sorted_items = sorted(converted.items(), key=lambda kv: int(kv[0]))
                return [item for _, item in sorted_items]
            return converted
        return value

    @classmethod
    def _normalize_l0_op_name(cls, op_name):
        parts = op_name.split(".")
        if len(parts) >= 4 and parts[0] == "Module" and parts[-1] == "forward" and parts[-2].isdigit():
            return ".".join(parts[:-2] + ["forward", parts[-2]])
        return op_name

    @classmethod
    def _parse_stat_key(cls, key):
        io_pattern = r"\.forward\.(input_kwargs|input|output)(?=\.|$)"
        # Prefer the indexed delimiter so a custom API named `forward` stays in the scope.
        match = re.search(r"\.[0-9]+" + io_pattern, key) or re.search(io_pattern, key)
        if match is None:
            return None

        op_name = cls._normalize_l0_op_name(key[: match.start(1) - 1])
        suffix = key[match.end() + 1 :]
        return op_name, match[1], suffix.split(".") if suffix else []

    @classmethod
    def _convert_stats_to_dump_data(cls, stats):
        dump_data = {}
        for key, record in stats.items():
            parsed = cls._parse_stat_key(key)
            if parsed is None:
                continue
            op_name, io_name, path_parts = parsed
            op_entry = dump_data.setdefault(op_name, {})
            tensor_record = cls._build_tensor_record(record)

            container_name = Const.INPUT_ARGS if io_name == "input" else io_name
            container = op_entry.setdefault(container_name, {})
            cls._assign_nested_value(container, path_parts or ["0"], tensor_record)

        for op_entry in dump_data.values():
            if Const.INPUT_ARGS in op_entry:
                op_entry[Const.INPUT_ARGS] = cls._compress_numeric_tree_to_list(op_entry[Const.INPUT_ARGS])
            if Const.OUTPUT in op_entry:
                op_entry[Const.OUTPUT] = cls._compress_numeric_tree_to_list(op_entry[Const.OUTPUT])
        return dump_data

    def _collect(self, module_name, io_name, value, mark_forward_start=False, call_started=None):
        if self.task == Const.NAN_CHECK:
            return self._collect_nan_check(module_name, value)
        has_collected = False
        has_marked = False
        call_started = [False] if call_started is None else call_started
        slice_info = self.slice_info
        for suffix, tensor in _iter_tensors(value):
            if not _is_collectable_tensor(tensor):
                continue
            tag = f"{self._module_scope(module_name)}.{io_name}"
            effective_suffix = suffix
            # The marker is consumed by the statistics aggregation path to
            # delimit a forward. Tensor dumps are user-facing artifacts, so
            # keep their names free of this implementation detail.
            if self.task != Const.TENSOR and mark_forward_start and not has_marked:
                effective_suffix = FORWARD_START_MARKER if not suffix else f"{FORWARD_START_MARKER}.{suffix}"
                has_marked = True
            if effective_suffix:
                tag = f"{tag}.{effective_suffix}"
            if self.task == Const.TENSOR:
                api_name = self._safe_file_stem(self._module_scope(module_name))
                acl_tensor_save(
                    tensor, self._tensor_save_path(tag), api_name, not call_started[0], self._switch_for_tensor(tensor)
                )
            else:
                stat_tensor = slice_by_config(tensor, slice_info)
                acl_stat(stat_tensor, tag, self._switch_for_tensor(stat_tensor))
            call_started[0] = True
            has_collected = True
        return has_collected

    @staticmethod
    def _snapshot_nan_inputs(args, kwargs, clone):
        # Mutating calls need the original inputs after their output decides saving.
        return [
            (io_name, suffix, tensor.detach().clone() if clone else tensor.detach())
            for io_name, value in (("input", args), ("input_kwargs", kwargs))
            for suffix, tensor in _iter_tensors(value)
            if _is_collectable_tensor(tensor)
        ]

    @staticmethod
    def _nan_flag(tensor):
        if tensor.numel() == 0 or not (tensor.is_floating_point() or tensor.is_complex()):
            return torch.zeros((), dtype=torch.bool, device=tensor.device)
        if tensor.is_floating_point() and tensor.element_size() <= 1:
            return None
        if tensor.is_complex():
            return torch.isnan(torch.amax(tensor.real)) | torch.isnan(torch.amax(tensor.imag))
        return torch.isnan(torch.amax(tensor))

    def _collect_nan_check(self, module_name, output, inputs=()):
        outputs = [
            (suffix, tensor.detach()) for suffix, tensor in _iter_tensors(output) if _is_collectable_tensor(tensor)
        ]
        tensors = [*inputs, *(("output", suffix, tensor) for suffix, tensor in outputs)]
        if not tensors:
            return False
        reference = outputs[0][1] if outputs else tensors[0][2]
        flags = []
        for _, tensor in outputs:
            flag = self._nan_flag(tensor)
            flags.append(flag.to(reference.device) if flag is not None else None)
        known_flags = [flag for flag in flags if flag is not None]
        switch = self._switch_for_tensor(reference)
        hit = known_flags[0] if known_flags else torch.zeros((), dtype=torch.bool, device=reference.device)
        for flag in known_flags[1:]:
            hit = torch.logical_or(hit, flag)
        save_switch = torch.logical_and(hit, switch)
        scope = self._module_scope(module_name)
        api_name = self._safe_file_stem(scope)
        for index, (io_name, suffix, tensor) in enumerate(tensors):
            tensor = tensor.to(hit.device)
            tail = f".{suffix}" if suffix else ""
            if self.detail:
                start = f".{FORWARD_START_MARKER}" if index == 0 else ""
                flag = flags[index - len(inputs)] if io_name == "output" else self._nan_flag(tensor)
                # An empty view carries dtype/shape without transferring tensor data.
                metadata = tensor.unsqueeze(-1)[..., :0]
                tag = f"{scope}.{io_name}{start}{tail}"
                acl_stat(flag if flag is not None else metadata, f"{NAN_FLAG_PREFIX}{tag}", switch)
                acl_stat(metadata, f"{NAN_STATS_PREFIX}{tag}", switch)
            path = self._tensor_save_path(f"{scope}.{io_name}{tail}")
            acl_tensor_save(tensor, path, api_name, index == 0, save_switch)
        return True

    def _convert_nan_stats(self, stats):
        result = {}
        saved_calls = {}
        nan_calls = {
            key[len(NAN_FLAG_PREFIX) :].rsplit(".forward.", 1)[0]
            for key, record in stats.items()
            if key.startswith(NAN_FLAG_PREFIX)
            and key.rsplit(".forward.", 1)[-1].split(".", 1)[0] == "output"
            and record.get("max")
        }
        for key, info in stats.items():
            if not key.startswith(NAN_STATS_PREFIX):
                continue
            key = key[len(NAN_STATS_PREFIX) :]
            dtype = info["dtype"]
            torch_dtype = getattr(torch, dtype.lower(), None)
            if isinstance(torch_dtype, torch.dtype):
                dtype = str(torch_dtype)
            flag = stats.get(f"{NAN_FLAG_PREFIX}{key}", {}).get("max")
            record = {
                "dtype": dtype,
                "shape": info["shape"][:-1],
                Const.IS_NAN: int(flag) if flag is not None else None,
            }
            call, io_path = key.rsplit(".forward.", 1)
            if call in nan_calls:
                scope = call.rsplit(".", 1)[0]
                calls = saved_calls.setdefault(scope, {})
                index = calls.setdefault(call, len(calls))
                name = self._safe_file_stem(f"{scope}.{index}.{io_path}")
                record["data_name"] = f"{name}{Const.PT_SUFFIX}"
            result[key] = record
        return result

    def _patch(self, model):
        dumper = self

        for module_name, module in model.named_modules():
            if hasattr(module, "_msprobe_aclgraph_origin_forward"):
                continue
            module_class_name = type(module).__name__
            collect_module = self._collect_module_enabled() and self._should_collect_module(
                module_name, module_class_name
            )
            should_wrap = collect_module or (self._collect_api_enabled() and not module_name)
            if not should_wrap:
                continue
            origin = module.forward

            @functools.wraps(origin)  # pylint: disable=cell-var-from-loop
            def wrapped_forward(
                *args,
                __origin=origin,
                __module_name=module_name,
                __module_class_name=module_class_name,
                __collect_module=collect_module,
                **kwargs,
            ):
                collect_module_data = dumper._running and __collect_module
                module_dump_name = (
                    dumper._module_scope_name(__module_name, __module_class_name) if collect_module_data else None
                )
                use_dispatch = (
                    dumper._running
                    and dumper._collect_api_enabled()
                    and TorchDispatchMode is not None
                    and not __module_name
                )
                dispatch_mode = _AclTorchDispatchMode(dumper) if use_dispatch else nullcontext()  # pylint: disable=possibly-used-before-assignment
                started = False
                call_started = [False]
                nan_inputs = ()
                if collect_module_data and dumper.task == Const.NAN_CHECK:
                    nan_inputs = dumper._dc(dumper._snapshot_nan_inputs, args, kwargs, True)
                # Child module hooks run inside the root API dispatch mode in mix.
                # Exclude collection operations while keeping model APIs visible.
                if collect_module_data and dumper.task != Const.NAN_CHECK:
                    for io_name, value in (("input", args), ("input_kwargs", kwargs)):
                        if not value:
                            continue
                        collected = dumper._dc(
                            dumper._collect,
                            module_dump_name,
                            io_name,
                            value,
                            mark_forward_start=not started,
                            call_started=call_started,
                        )
                        started = started or collected

                with dispatch_mode:
                    output = __origin(*args, **kwargs)

                if collect_module_data:
                    if dumper.task == Const.NAN_CHECK:
                        dumper._dc(dumper._collect_nan_check, module_dump_name, output, nan_inputs)
                    else:
                        dumper._dc(
                            dumper._collect,
                            module_dump_name,
                            "output",
                            output,
                            mark_forward_start=not started,
                            call_started=call_started,
                        )
                return output

            module.forward = wrapped_forward
            module._msprobe_aclgraph_origin_forward = origin

    def register_custom_api(self):
        """Install configured custom API wrappers before capture without activating collection."""
        if not self.custom_api:
            return
        targets = discover_custom_apis(self.custom_api, original_attr="_msprobe_aclgraph_origin")
        wrappers = {}
        for owner, name, api_name in targets:
            # Instance attributes use the already-bound callable from getattr.
            class_owner = inspect.isclass(owner)
            descriptor = inspect.getattr_static(owner, name, None) if class_owner else None
            if isinstance(descriptor, staticmethod):
                function, bind = descriptor.__func__, staticmethod
            elif isinstance(descriptor, classmethod):
                function, bind = descriptor.__func__, classmethod
            elif isinstance(descriptor, ClassMethodDescriptorType):
                function, bind = descriptor, classmethod
            else:
                function, bind = getattr(owner, name), None
            origin = getattr(function, "_msprobe_aclgraph_origin", function)
            key = (id(origin), api_name)
            if getattr(function, "_msprobe_aclgraph_dumper", None) is self and (not class_owner or name in vars(owner)):
                wrappers.setdefault(key, function)
                continue
            wrapper = wrappers.get(key)
            if wrapper is None:
                skip_receiver = class_owner and bind is not staticmethod
                wrapper = self._make_custom_api_wrapper(origin, api_name, skip_receiver=skip_receiver)
                wrappers[key] = wrapper
            setattr(owner, name, bind(wrapper) if bind is not None else wrapper)

    @staticmethod
    def _custom_api_writes(origin):
        try:
            params = inspect.signature(origin).parameters.values()
        except (TypeError, ValueError):
            return ()
        return tuple(
            (None if param.kind == inspect.Parameter.KEYWORD_ONLY else index, param.name)
            for index, param in enumerate(params)
            if param.name == "out"
            and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        )

    def _make_custom_api_wrapper(self, origin, api_name, skip_receiver=False):
        nan_check = self.task == Const.NAN_CHECK
        writes = self._custom_api_writes(origin) if nan_check else ()

        @functools.wraps(origin)
        def wrapped(*args, **kwargs):
            if not self._running or self._is_dispatch_collecting():
                return origin(*args, **kwargs)
            collected_args = (None, *args[1:]) if skip_receiver else args
            if nan_check:
                inputs = self._dc(self._snapshot_nan_inputs, collected_args, kwargs, True)
                output = origin(*args, **kwargs)
                collected_output = output
                if writes:
                    collected_output = self._dc(_outputs_with_writes, output, args, kwargs, writes)
                self._dc(self._collect_nan_check, api_name, collected_output, inputs)
                return output

            call_started = [False]
            for io_name, value in (("input", collected_args), ("input_kwargs", kwargs)):
                if value:
                    self._dc(self._collect, api_name, io_name, value, not call_started[0], call_started)
            output = origin(*args, **kwargs)
            self._dc(self._collect, api_name, "output", output, not call_started[0], call_started)
            return output

        wrapped._msprobe_aclgraph_origin = origin
        wrapped._msprobe_aclgraph_dumper = self
        return wrapped

    def _synchronize(self):
        if torch_npu is not None:
            try:
                torch_npu.npu.synchronize()
                return
            except Exception:  # nosec B110 - fall through to CUDA sync on NPU failure
                pass
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def start(self, model):
        self.rank_id = self._resolve_rank_id()
        if not self._should_dump_current_rank():
            self._running = False
            return
        # Keep the switch transfer outside compiled forward/capture. Otherwise
        # tracing can turn the state update into a graph output used by prefill.
        parameter = next(model.parameters(), None)
        if parameter is not None and not parameter.is_meta:
            self.switch = self.switch.to(parameter.device)
            if parameter.device.type == "npu":
                set_acl_stat_switch(self.switch, self.dump_enable)
        if self.dump_tensor:
            self._prepare_tensor_data_dir()
        self.register_custom_api()
        self._patch(model)
        self._running = True

    def step(self, dump=True):
        if not self._running:
            return

        if self.task == Const.TENSOR:
            self._refresh_dump_enable()
            self._synchronize()
            self._archive_tensor_data_dir()
            return
        # Finish the previous forward before publishing the next switch value.
        # Disabled callbacks need no D2H; step adds no extra synchronization.
        if not self.dump_enable:
            self._refresh_dump_enable()
            if dump:
                self.step_id += 1
            return
        self._synchronize()
        stats = dict(get_acl_stat_dict(clear=True))
        self._refresh_dump_enable()
        if not dump:
            if self.dump_tensor:
                for name in os.listdir(self._tensor_data_dir_path):
                    os.remove(os.path.join(self._tensor_data_dir_path, name))
            return
        if self.task == Const.NAN_CHECK:
            if not self.detail:
                self._archive_tensor_data_dir()
                return
            if not stats:
                self.step_id += 1
                return
            stats = self._convert_nan_stats(stats)
        elif any(
            any(record.get(name) is None for name in ("min", "max", "mean", "norm"))
            for key, record in stats.items()
            if self._parse_stat_key(key) is not None
        ):
            logger.warning("Invalid statistics detected. Please use tensor mode to collect the affected data.")

        dump_json = {
            "task": self.task,
            "level": self.level,
            "framework": Const.PT_FRAMEWORK,
            "dump_data_dir": self._step_tensor_data_dir() if self.dump_tensor else None,
            "data": self._convert_stats_to_dump_data(stats),
        }
        file_path = os.path.join(self._step_rank_dir(), "dump.json")
        save_json(file_path, dump_json, indent=2)
        if self.dump_tensor:
            self._archive_tensor_data_dir()
        else:
            self.step_id += 1
