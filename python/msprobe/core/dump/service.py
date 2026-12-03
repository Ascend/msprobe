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

import copy
import functools
import os
from abc import ABC, abstractmethod
from collections import defaultdict

from msprobe.core.common.exceptions import DistributedNotInitializedError
from msprobe.core.common.file_utils import create_directory, find_proc_dir, FileChecker, FileCheckConst
from msprobe.core.common.megatron_utils import MegatronStepInfo
from msprobe.core.common.runtime import Runtime
from msprobe.core.common.utils import Const, print_tools_ends_info, DumpPathAggregation
from msprobe.core.dump.api_dump.api_registry import ApiRegistry
from msprobe.core.dump.data_dump.data_collector import build_data_collector
from msprobe.core.dump.data_dump.json_writer import is_json_enabled
from msprobe.core.dump.hook_manager import BaseHookManager
from msprobe.core.dump.kernel_dump.kernel_config import create_kernel_config_json


class BaseService(ABC):
    def __init__(self, config):
        self.bench_dump_iter_dir = None
        self.config = copy.deepcopy(config)
        self.config.level = getattr(config, 'level_ori', config.level)
        self.model = None
        self.data_collector = build_data_collector(self.config)
        self.current_iter = 0
        self.loop = 0
        self.init_step = 0
        self.cur_token_id = 0
        self.first_start = True
        self.primitive_switch = False
        self.current_rank = None
        self.current_pid = os.getpid()
        self.dump_iter_dir = None
        self.should_stop_service = False
        # load-only: step()-driven step count used to keep the load step advancing
        # after should_stop_service freezes loop (see _sync_tensor_loader); advanced
        # in step() before the should_stop_service early return so it stays 1:1 with
        # training steps regardless of how many times start() is called per step
        self._load_step_count = 0
        self.hooked_modules = []
        self.ori_customer_func = {}
        self.debug_variable_counter = None
        self.current_step_first_debug_save = True
        self.logger = None  # injected in subclass
        self.api_register = None  # injected in subclass
        self.api_template = None  # injected in subclass
        self.hook_manager = None  # 子类中注入
        self._init_specific_components()
        self._register_api_hook()

    @property
    def _is_debug_level(self):
        return self.config.level == Const.LEVEL_DEBUG

    @property
    def _is_l2_level(self):
        return self.config.level == Const.LEVEL_L2

    @property
    def _is_mix_level(self):
        return self.config.level == Const.LEVEL_MIX

    @property
    def _is_need_module_hook(self):
        if self.config.level in [Const.LEVEL_MIX, Const.LEVEL_L0]:
            return True
        # force module hooks when load is active (override needs module hooks even if level=L1)
        load_config = getattr(self.config, 'load_config', None)
        if load_config and load_config.is_enabled:
            return True
        return False

    @property
    def _is_need_api_hook(self):
        return self.config.level in [Const.LEVEL_MIX, Const.LEVEL_L1, Const.LEVEL_L2]

    @property
    def _is_no_dump_step(self):
        return self.config.step and self.current_iter not in self.config.step

    @property
    def _is_no_dump_rank(self):
        return self.config.rank and self.current_rank not in self.config.rank

    @property
    def _is_dump_enabled(self):
        dump_enable = getattr(self.config, "dump_enable", None)
        return True if dump_enable is None else dump_enable

    @property
    def _need_tensor_data(self):
        """Whether tensor data collection is required."""
        return bool(
            self.config.task in self.data_collector.tasks_need_tensor_data
            or (self.config.task == Const.STATISTICS and self.config.tensor_list)
            or (self.config.task == Const.NAN_CHECK and self.config.nan_check_mode == Const.NAN_CHECK_MODE_ISNAN)
        )

    @property
    @abstractmethod
    def _get_framework_type(self):
        """Return framework type."""
        pass

    @staticmethod
    @abstractmethod
    def _get_current_rank():
        """Return current rank id."""
        pass

    @staticmethod
    def _change_jit_switch(status):
        """Toggle JitDump switch. MindSpore subclass overrides."""
        pass

    def _sync_tensor_loader(self, rank_id=None):
        """Keep the tensor loader aligned with the current step/rank on every start().

        Load-specific: module hooks (including the load override) stay mounted on
        ranks/steps excluded by the dump rank/step filters, so the loader must be
        refreshed before those filters' early returns in start(). This helper is
        deliberately independent of the generic first_start rank resolution:
        self.current_rank and Runtime.current_rank stay owned by that block, and
        the rank used here only falls back to a local resolution while unset.
        """
        module_processor = getattr(self, 'module_processor', None)
        tensor_loader = getattr(module_processor, 'tensor_loader', None) if module_processor else None
        if tensor_loader is None:
            return
        rank = self.current_rank
        if rank is None:
            # filtered ranks/steps may return before the first_start block
            # resolves self.current_rank; resolve locally for the loader only
            if rank_id is not None:
                rank = rank_id
            else:
                try:
                    rank = self._get_current_rank()
                except DistributedNotInitializedError:
                    rank = None
        step = self.current_iter
        if self.should_stop_service:
            # step() returns before loop += 1 once should_stop_service is set, so
            # current_iter freezes at the first step past the dump range; use the
            # step()-driven load counter instead (robust to repeated start() calls
            # within one training step, unlike a per-start increment)
            step = self.init_step + self._load_step_count
        else:
            # keep the counter aligned with the authoritative source while it still
            # advances (also self-heals after a config reload resets the flag)
            self._load_step_count = self.loop
        tensor_loader.update_step_rank(step, rank)

    def start(self, model=None, token_range=None, rank_id=None, scheduled_tokens=None):
        """Common start flow."""
        # Reset per-thread hook bookkeeping at session start. If an API raised
        # mid-collection in a previous session, its leaked inner_api_count would
        # silently disable API collection for every later session that never
        # calls step().
        BaseHookManager.reset_status()
        self._process_iteration()
        if not self._is_dump_enabled:
            self._disable_dump_runtime()
            return
        if self._is_debug_level:
            return
        # load-specific: refresh tensor loader state before any dump-filter early
        # return below (module hooks incl. load override stay mounted on filtered
        # ranks/steps); generic rank resolution stays in the first_start block.
        self._sync_tensor_loader(rank_id)
        if model:
            self.model = model
        if self._is_need_module_hook and self.model not in self.hooked_modules:
            self._register_module_hook()
            self.hooked_modules.append(self.model)
        if self._need_stop_service():
            return
        if not self._need_dump_data(scheduled_tokens):
            self._disable_dump_runtime()
            return
        Runtime.is_running = True
        self.cur_token_id = 0
        if self.first_start:
            if rank_id is not None:
                self.current_rank = rank_id
            else:
                try:
                    self.current_rank = self._get_current_rank()
                except DistributedNotInitializedError:
                    self.current_rank = None
            Runtime.current_rank = self.current_rank
            if self._is_no_dump_rank:
                Runtime.is_running = False
                return
            self._register_hook()
            if hasattr(self.data_collector.data_processor, 'prepare_nan_buffer'):
                self.data_collector.data_processor.prepare_nan_buffer()
            self.first_start = False

            if token_range:
                self._register_infer_count_hook(self.model, token_range)
        elif self._is_no_dump_rank:
            Runtime.is_running = False
            return

        # load-only mode: dump_after_load=false, only override, no dump.
        # If load.step specifies specific steps and current step is not in range,
        # skip entirely — no override, no log, no overhead.
        load_config = getattr(self.config, 'load_config', None)
        if load_config and load_config.is_enabled and not load_config.dump_after_load:
            module_processor = getattr(self, 'module_processor', None)
            tensor_loader = getattr(module_processor, 'tensor_loader', None) if module_processor else None
            if tensor_loader and not tensor_loader.active:
                Runtime.is_running = False
                return
            Runtime.is_running = False
            self.primitive_switch = False
            self._change_jit_switch(False)
            self.logger.info_on_rank_0(f"{Const.TOOL_NAME}: debugger.start() is set successfully")
            self.logger.info_on_rank_0(f"Dump switch is turned on at step {self.current_iter}. ")
            self.logger.info_on_rank_0("Load-only mode: module input override active, dump disabled.")
            return

        self.logger.info_on_rank_0(f"{Const.TOOL_NAME}: debugger.start() is set successfully")
        if token_range is None:
            self.primitive_switch = True
            self._change_jit_switch(True)
            self.logger.info_on_rank_0(f"Dump switch is turned on at step {self.current_iter}. ")

        self.create_dirs()
        self.logger.info_on_rank_0(f"Dump data will be saved in {self.dump_iter_dir}.")

    def stop(self):
        """Common stop flow."""
        if not self._is_dump_enabled:
            self._disable_dump_runtime()
            return
        # load is independent of the dump step/rank filters and of the dump
        # stop-service state: hooks (incl. load override) keep running there,
        # so unhit-module reporting must run there too.
        load_config = getattr(self.config, 'load_config', None)
        if load_config and load_config.is_enabled:
            module_processor = getattr(self, 'module_processor', None)
            tensor_loader = getattr(module_processor, 'tensor_loader', None) if module_processor else None
            # load-only mode and current step not in load.step range: skip stop logic silently
            if not load_config.dump_after_load and tensor_loader and not tensor_loader.active:
                return
            if tensor_loader and tensor_loader.active:
                tensor_loader.check_unhit()
        if self._is_debug_level or self.should_stop_service:
            return
        if self._is_no_dump_step or self._is_no_dump_rank:
            return
        self.logger.info_on_rank_0(
            f"{Const.TOOL_NAME}: debugger.stop() is set successfully. "
            "Please set debugger.start() to turn on the dump switch again. "
        )
        Runtime.is_running = False
        self.primitive_switch = False
        self._change_jit_switch(False)
        if self._is_l2_level:
            return
        self._flush_dump_result()

    def step(self):
        """Common step flow."""
        # load-only: advance before the early return below so the load step keeps
        # tracking training steps once should_stop_service freezes loop
        self._load_step_count += 1
        if self.should_stop_service:
            return
        self._flush_dump_result()
        self.current_step_first_debug_save = True
        self.loop += 1
        self._reset_status()
        MegatronStepInfo.reset()

    def save(self, variable, name, save_backward):
        """
        Args:
            variable: Union[List[variable], dict{str: variable}, tensor, str, float, int]
            name: str
            save_backward: boolean
        Return:
            void
        """
        if not self._is_dump_enabled:
            return
        if not self._is_debug_level:
            return
        self.current_iter = self.loop + self.init_step
        if self._is_no_dump_step:
            return

        if self.current_step_first_debug_save:
            try:
                self.current_rank = self._get_current_rank()
            except DistributedNotInitializedError:
                self.current_rank = None

            self.create_dirs()
            self.debug_variable_counter = defaultdict(int)
            self.current_step_first_debug_save = False

        count = self.debug_variable_counter[name]
        self.debug_variable_counter[name] += 1

        name_with_count = f"{name}.{count}"
        grad_name_with_count = f"{name}_grad.{count}"

        # forward save
        self.data_collector.debug_data_collect_forward(variable, name_with_count)

        # backward save
        if save_backward:
            self.data_collector.debug_data_collect_backward(variable, grad_name_with_count)

    def register_custom_api(self, module, api_name, api_prefix):
        self.ori_customer_func[str(module) + Const.SEP + api_name] = getattr(module, api_name)
        ApiRegistry.register_custom_api(
            module, api_name, api_prefix, functools.partial(self.build_hook, Const.API), self.api_template
        )
        self.logger.info_on_rank_0(f"Custom api registered: {getattr(module, '__name__', str(module))}.{api_name}")

    def restore_custom_api(self, module, api):
        ori_func = self.ori_customer_func.get(str(module) + Const.SEP + api)
        if ori_func:
            setattr(module, api, ori_func)
            self.logger.info_on_rank_0(f"Custom api restored: {getattr(module, '__name__', str(module))}.{api}")

    def build_hook(self, hook_type, name):
        return self.hook_manager.build_hook(hook_type, name)

    def apply_runtime_config(self, config):
        self._update_config(config)
        self._refresh_data_collector()
        self._reset_runtime_for_new_config()

    def create_dirs(self):
        """Unified directory creation flow."""
        create_directory(self.config.dump_path)
        if Runtime.run_mode == Const.PYNATIVE_GRAPH_MODE:
            self.dump_iter_dir = os.path.join(self.config.dump_path, Const.PYNATIVE_MODE, f"step{self.current_iter}")
        else:
            self.dump_iter_dir = os.path.join(self.config.dump_path, f"step{self.current_iter}")

        if getattr(self.config, "bench_path", None):
            self.bench_dump_iter_dir = os.path.join(self.config.bench_path, f"step{self.current_iter}")
        else:
            self.bench_dump_iter_dir = None

        if self._is_l2_level:
            self._create_l2_dirs(self.current_rank)
        else:
            self._create_default_dirs(self.current_rank)

    @abstractmethod
    def _init_specific_components(self):
        """Initialize framework-specific components."""
        pass

    @abstractmethod
    def _register_hook(self):
        """Register hooks."""
        pass

    @abstractmethod
    def _register_module_hook(self):
        """Register module-level hooks."""

    def _need_stop_service(self):
        if self.should_stop_service:
            return True
        end_service = (
            self.config.step
            and self.current_iter > max(self.config.step)
            or self.data_collector
            and self.data_collector.data_processor.is_terminated
        )
        if end_service:
            self.primitive_switch = False
            self._change_jit_switch(False)
            Runtime.is_running = False
            self.should_stop_service = True
            print_tools_ends_info()
            return True
        if self._is_no_dump_step:
            return True
        return False

    def _need_dump_data(self, scheduled_tokens=None):
        """Decide whether to dump data for this step. Override in subclass.
        Returns:
            bool: True if should dump data, False if should skip.
        """
        return True

    def _register_api_hook(self):
        if self._is_need_api_hook:
            self.api_register.initialize_hook(functools.partial(self.build_hook, Const.API))
            self.api_register.register_all_api()
            self.logger.info_on_rank_0(
                f"The api {self.config.task} hook function is successfully mounted to the model."
            )

    def _register_infer_count_hook(self, root_model, token_range):
        """
        Determine token index by model forward count.
        param root_model: model for inference collection.
        param token_range: [start, end], both inclusive.
        return: None
        """

        def infer_hook(model, args):
            if self.should_stop_service:
                return
            if self.cur_token_id == 0:
                Runtime.is_running = False
                self.primitive_switch = False
                self._change_jit_switch(False)
            if self.cur_token_id == token_range[0]:
                Runtime.is_running = True
                self.primitive_switch = True
                self._change_jit_switch(True)
                self.logger.info_on_rank_0(f"Current token id: {self.cur_token_id}, start dump infer token.")
            elif token_range[0] < self.cur_token_id <= token_range[1]:
                self.logger.debug(f"Current token id: {self.cur_token_id}.")
            elif self.cur_token_id == token_range[1] + 1:
                Runtime.is_running = False
                self.primitive_switch = False
                self._change_jit_switch(False)
                self.logger.info_on_rank_0(
                    f"Current token id: {self.cur_token_id}, exceed token_range, early stop dump infer token."
                )
            self.cur_token_id += 1

        # root_model is guaranteed to be Module/Cell or [Module/Cell]
        if root_model and isinstance(root_model, list):
            root_model = root_model[0]
            self.logger.warning_on_rank_0(
                "Infer model can only input one to support token_range, choose the first one."
            )

        root_model.register_forward_pre_hook(infer_hook)

    def _create_l2_dirs(self, cur_rank):
        create_directory(self.dump_iter_dir)
        self.config.kernel_config_path = create_kernel_config_json(self.dump_iter_dir, self.current_pid)

    def _create_default_dirs(self, cur_rank):
        subdir = f"{Const.RANK}{cur_rank}" if cur_rank is not None else f"{Const.PROC}{self.current_pid}"
        dump_dir = os.path.join(self.dump_iter_dir, subdir)

        bench_dump_dir = None
        if self.bench_dump_iter_dir:
            if cur_rank is not None:
                bench_dump_dir = os.path.join(self.bench_dump_iter_dir, subdir)
            else:
                bench_dump_dir = find_proc_dir(self.bench_dump_iter_dir)
            FileChecker(bench_dump_dir, FileCheckConst.DIR).common_check()

        dump_data_dir = None
        if self._need_tensor_data:
            dump_data_dir = os.path.join(dump_dir, "dump_tensor_data")

        if is_json_enabled(self.config):
            create_directory(dump_data_dir or dump_dir)

        self._configure_dump_paths(dump_dir, dump_data_dir, bench_dump_dir)

    def _configure_dump_paths(self, dump_dir, dump_data_dir, bench_dump_dir):
        dump_path_aggregation = DumpPathAggregation()
        dump_path_aggregation.dump_file_path = os.path.join(dump_dir, "dump.json")
        dump_path_aggregation.stack_file_path = os.path.join(dump_dir, "stack.json")
        dump_path_aggregation.construct_file_path = os.path.join(dump_dir, "construct.json")
        dump_path_aggregation.dump_error_info_path = os.path.join(dump_dir, "dump_error_info.log")
        dump_path_aggregation.dump_tensor_data_dir = dump_data_dir
        dump_path_aggregation.debug_file_path = os.path.join(dump_dir, "debug.json")
        if bench_dump_dir:
            dump_path_aggregation.bench_dump_file_path = os.path.join(bench_dump_dir, "dump.json")
        self.data_collector.update_dump_paths(dump_path_aggregation)
        self.data_collector.initialize_json_file(self._get_framework_type)

    def _process_iteration(self):
        """Update iteration counters."""
        self.current_iter = self.loop + self.init_step
        self.data_collector.update_iter(self.current_iter)
        Runtime.current_iter = self.current_iter

    def _process_async_dump(self):
        """Process async dump."""
        if self.config.async_dump and self.config.task in [Const.STATISTICS, Const.TENSOR]:
            self.data_collector.data_processor.dump_async_data()

    def _flush_dump_result(self):
        if not self._is_dump_enabled:
            return
        self._process_async_dump()
        self.data_collector.write_json()

    def _update_config(self, config):
        self.config = copy.deepcopy(config)
        self.config.level = getattr(config, 'level_ori', config.level)

    def _refresh_data_collector(self):
        if self.data_collector is not None:
            self.data_collector.invalidate()
        self.data_collector = build_data_collector(self.config)
        if self.hook_manager is not None:
            self.hook_manager.config = self.config
            self.hook_manager.data_collector = self.data_collector

    def _disable_dump_runtime(self):
        Runtime.is_running = False
        self.primitive_switch = False
        self._change_jit_switch(False)

    def _reset_runtime_for_new_config(self):
        self._disable_dump_runtime()
        self.should_stop_service = False
        self.current_step_first_debug_save = True
        self.debug_variable_counter = None
        self.cur_token_id = 0

    def _reset_status(self):
        """Reset common runtime status."""
        self.data_collector.reset_status()
        self.hook_manager.reset_status()
        if self._is_l2_level:
            self.data_collector.data_processor.reset_status()
