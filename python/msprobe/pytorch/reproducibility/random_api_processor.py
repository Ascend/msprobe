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

import functools
import inspect
import os
import random
from collections import defaultdict
from typing import List, Callable, Any

import numpy as np
import torch

from msprobe.core.common.file_utils import load_yaml, write_csv
from msprobe.pytorch.common.log import logger
from msprobe.pytorch.reproducibility.common import (
    Const,
    gpu_available,
    npu_available,
    create_csv,
    get_rank_id,
    rename_csv,
)
from msprobe.pytorch.reproducibility.cpu_random import CpuRandom


class GlobalRandomApiProcessor:
    _torch_libraries = ("torch_random", "tensor_random")
    _instance = None
    _has_fixed = False
    _has_saved = False
    _has_patched = False
    _initialized = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.yaml_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "random_api_list.yaml")
        self.api_dict = load_yaml(self.yaml_path)
        self.reset_state = False
        self.state = None
        self.cpu_random = None
        self.enable_dump = False
        self.rank = None
        self.csv_path = None
        self.api_count = defaultdict(int)
        self._original_funcs = {}
        self._wrappers = {}
        self._initialized = True

    @staticmethod
    def _get_state() -> Any:
        state = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state()}
        if gpu_available:
            state['torch_gpu'] = torch.cuda.get_rng_state_all()
        if npu_available:
            state['torch_npu'] = torch.npu.get_rng_state_all()
        return state

    @staticmethod
    def _set_state(state: Any) -> None:
        if not state:
            return

        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch_cpu'])
        if gpu_available and 'torch_gpu' in state:
            torch.cuda.set_rng_state_all(state['torch_gpu'])
        if npu_available and 'torch_npu' in state:
            torch.npu.set_rng_state_all(state['torch_npu'])

    @staticmethod
    def analyze_stack(name) -> str:
        stack_str = []
        try:
            api_stack = inspect.stack()[3:]
        except Exception as e:
            failed_info = f"Failed to get stack info for {name}: {e}."
            logger.warning(failed_info)
            stack_str.append(failed_info)
            api_stack = None

        if api_stack:
            for _, path, line, func, code, _ in api_stack:
                if not code:
                    continue
                stack_line = f"File {path}, line {str(line)}, in {func}, \n {code[0].strip()} \n"
                stack_str.append(stack_line)

        return "".join(stack_str)

    def _write_stack(self, name: str, library: str) -> None:
        prefix_name = f"{library}.{name}"
        api_name = f"{prefix_name}.{self.api_count[prefix_name]}"
        stack_info = self.analyze_stack(api_name)
        if self.rank is None:
            cur_rank = get_rank_id()
            if cur_rank is not None:
                self.rank = cur_rank
                self.csv_path = rename_csv(self.csv_path, cur_rank)

        write_csv([[api_name, stack_info]], self.csv_path)
        self.api_count[prefix_name] += 1
        logger.debug(f"The {api_name} has been written to {self.csv_path}.")

    def _create_wrapper(self, api_name: str, library: str, origin_func: Callable) -> Callable:
        @functools.wraps(origin_func)
        def wrapper(*args, **kwargs):
            # A debugger can keep calling an old wrapper after we unpatch.
            if not wrapper._msprobe_active:
                return origin_func(*args, **kwargs)
            if self.reset_state:
                self._set_state(self.state)
            try:
                if self.cpu_random is not None and library in self._torch_libraries:
                    result = self.cpu_random.run(api_name, origin_func, args, kwargs, self.reset_state)
                else:
                    result = origin_func(*args, **kwargs)
            finally:
                if self.reset_state:
                    self._set_state(self.state)
            if self.enable_dump:
                self._write_stack(api_name, library)
            return result

        wrapper._msprobe_active = True
        return wrapper

    def _patch_functions(self, library: str, func_names: List[str], module) -> None:
        for name in func_names:
            key = (library, name)
            if key not in self._original_funcs and hasattr(module, name):
                origin_func = getattr(module, name)
                wrapped_func = self._create_wrapper(api_name=name, library=library, origin_func=origin_func)
                setattr(module, name, wrapped_func)
                self._original_funcs[key] = origin_func
                self._wrappers[key] = wrapped_func

    def _patch(self) -> None:
        torch_only = self.cpu_random is not None and not (self.reset_state or self.enable_dump)
        for library_name, func_names in self.api_dict.items():
            if torch_only and library_name not in self._torch_libraries:
                self._unpatch_functions(library_name, func_names, Const.API_MAPPING[library_name])
            else:
                self._patch_functions(library_name, func_names, Const.API_MAPPING[library_name])
        GlobalRandomApiProcessor._has_patched = True

    @classmethod
    def configure(cls, seed: int, is_enhanced: bool, use_cpu: bool) -> None:
        if not (use_cpu or is_enhanced or cls._has_patched):
            return
        # A new seed must replace both the per-device streams and the enhanced snapshot.
        processor = cls()
        processor.cpu_random = CpuRandom(seed) if use_cpu else None
        if is_enhanced:
            processor.fix_random_state(refresh=True)
        else:
            processor.unfix_random_state()

    def _sync_patches(self) -> None:
        if self.reset_state or self.enable_dump or self.cpu_random is not None:
            self._patch()
        else:
            self._unpatch()

    def fix_random_state(self, refresh=False) -> None:
        if GlobalRandomApiProcessor._has_fixed and not refresh:
            return
        self.reset_state = True
        self.state = self._get_state()
        self._patch()
        GlobalRandomApiProcessor._has_fixed = True

    def save_random_api(self, output_path) -> None:
        if GlobalRandomApiProcessor._has_saved:
            return
        self.enable_dump = True
        self.rank = get_rank_id()
        self.csv_path = create_csv(output_path, self.rank)
        self._patch()
        GlobalRandomApiProcessor._has_saved = True

    def _unpatch_functions(self, library: str, func_names: List[str], module) -> None:
        for name in func_names:
            key = (library, name)
            if key in self._original_funcs:
                original = self._original_funcs.pop(key)
                wrapped = self._wrappers.pop(key)
                wrapped._msprobe_active = False
                # Leave wrappers installed by other tools intact.
                if getattr(module, name, None) is wrapped:
                    setattr(module, name, original)

    def _unpatch(self) -> None:
        if not GlobalRandomApiProcessor._has_patched:
            return
        for library_name, func_names in self.api_dict.items():
            self._unpatch_functions(library_name, func_names, Const.API_MAPPING[library_name])
        GlobalRandomApiProcessor._has_patched = False

    def unfix_random_state(self) -> None:
        self.reset_state = False
        self.state = None
        GlobalRandomApiProcessor._has_fixed = False
        self._sync_patches()

    def unsave_random_api(self) -> None:
        self.enable_dump = False
        self.rank = None
        self.csv_path = None
        self.api_count = defaultdict(int)
        GlobalRandomApiProcessor._has_saved = False
        self._sync_patches()

    def unpatch(self) -> None:
        self.cpu_random = None
        self.reset_state = False
        self.state = None
        self.enable_dump = False
        self.rank = None
        self.csv_path = None
        self.api_count = defaultdict(int)
        GlobalRandomApiProcessor._has_fixed = False
        GlobalRandomApiProcessor._has_saved = False
        self._unpatch()
