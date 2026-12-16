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
from types import ClassMethodDescriptorType

import torch

from msprobe.core.common.runtime import Runtime
from msprobe.core.common.utils import Const
from msprobe.core.dump.service import BaseService
from msprobe.pytorch.common.log import logger
from msprobe.pytorch.common.utils import get_rank_if_initialized
from msprobe.pytorch.dump.module_dump.module_processor import ModuleProcessor
from msprobe.pytorch.dump.api_dump.api_register import (
    get_api_register,
    ApiTemplate,
    redirect_wait,
    reset_dist_collect_func,
)
from msprobe.pytorch.dump.api_dump.hook_module import HOOKModule
from msprobe.pytorch.dump.api_dump.pt_hook_manager import PytorchHookManager
from msprobe.pytorch.dump.api_dump.register_optimizer_hook import register_optimizer_hook
from msprobe.pytorch.dump.api_dump.script_wrapper import wrap_script_func, preprocess_func
from msprobe.pytorch.dump.api_dump import script_wrapper


class PytorchService(BaseService):
    @property
    def _get_framework_type(self):
        return Const.PT_FRAMEWORK

    @staticmethod
    def _get_current_rank():
        return get_rank_if_initialized()

    def register_configured_apis(self, bindings):
        for owner, name, api_name, descriptor, package in bindings:
            key = (id(owner), name)
            if key in self._configured_apis:
                continue
            function = descriptor.__func__ if isinstance(descriptor, (staticmethod, classmethod)) else descriptor
            if isinstance(owner, type) and not self._can_register_method(owner, name, function, package):
                continue

            wrapper = self._wrap_configured_api(api_name, function)
            if isinstance(descriptor, (classmethod, ClassMethodDescriptorType)):
                wrapper = classmethod(wrapper)
            elif isinstance(descriptor, staticmethod):
                wrapper = staticmethod(wrapper)

            # Built-in or YAML hooks may have replaced the discovered binding.
            if inspect.getattr_static(owner, name, None) is not descriptor:
                continue
            original = vars(owner).get(name)
            try:
                setattr(owner, name, wrapper)
            except (AttributeError, TypeError) as error:
                logger.warning(f"Cannot register custom_api {api_name}: {error}")
                continue
            self._configured_apis[key] = (original, wrapper)

    def restore_custom_api(self, module, api):
        key = (id(module), api)
        if key not in self._configured_apis:
            super().restore_custom_api(module, api)
            return
        original, wrapper = self._configured_apis.pop(key)
        if vars(module).get(api) is not wrapper:
            return
        if original is None:
            delattr(module, api)
        else:
            setattr(module, api, original)

    @staticmethod
    def _can_register_method(owner, name, function, package):
        # Autograd detects protocol overrides by comparing the original methods.
        if issubclass(owner, torch.autograd.Function) and hasattr(torch.autograd.Function, name):
            if package is None:
                raise ValueError(f"custom_api cannot wrap the torch.autograd.Function protocol method {name}")
            return False
        if package is None:
            # Wrapping Module's default extra-state hooks makes PyTorch treat them as overrides.
            if issubclass(owner, torch.nn.Module) and (
                function is torch.nn.Module.get_extra_state or function is torch.nn.Module.set_extra_state
            ):
                raise ValueError(f"custom_api cannot wrap the default torch.nn.Module.{name} method")
            return True
        if not package:
            return False

        def in_package(module):
            return module == package or (module or "").startswith(package + ".")

        return in_package(owner.__module__) and (
            in_package(getattr(function, "__module__", None)) or getattr(function, "__objclass__", None) is owner
        )

    def _wrap_configured_api(self, api_name, function):
        prefix, _, name = api_name.rpartition(Const.SEP)
        build_hook = functools.partial(self.build_hook, Const.API)

        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if not Runtime.is_running or not self._is_need_api_hook:
                return function(*args, **kwargs)
            return self.api_template(name, function, prefix, build_hook)(*args, **kwargs)

        wrapped._msprobe_eager_origin = function
        return wrapped

    def apply_runtime_config(self, config):
        old_need_api_hook = self._is_need_api_hook
        old_dump_enabled = self._is_dump_enabled
        super().apply_runtime_config(config)
        self._refresh_module_processor()
        self._sync_api_hook_state(old_need_api_hook, old_dump_enabled)

    def reset_status(self):
        self._reset_status()

    def _init_specific_components(self):
        # pylint: disable=attribute-defined-outside-init
        self.logger = logger
        self.api_register = get_api_register()
        self.module_processor = None
        self._refresh_module_processor()
        self.hook_manager = PytorchHookManager(self.data_collector, self.config)
        self.api_template = ApiTemplate
        self._configured_apis = {}

    def _refresh_module_processor(self):
        load_config = getattr(self.config, 'load_config', None)
        scope = self.data_collector.scope
        if self.module_processor is None:
            # pylint: disable=attribute-defined-outside-init
            self.module_processor = ModuleProcessor(scope, load_config=load_config)
            return
        self.module_processor.refresh(scope, load_config=load_config)

    def _need_dump_data(self, scheduled_tokens=None):
        self.config.update_slice_info(scheduled_tokens, False)
        if scheduled_tokens is None:
            return True
        if not self.config.check_scheduled_tokens(scheduled_tokens):
            return True
        if self.config.request_id not in scheduled_tokens:
            self.logger.warning(
                f"{self.config.request_id} not found in scheduled_tokens, step {self.current_iter} will not be dumped"
            )
            return False
        self.config.update_slice_info(scheduled_tokens, True)
        return True

    def _register_hook(self):
        if self._is_mix_level:
            register_optimizer_hook(self.data_collector)

    def _register_api_hook(self):
        if not self._is_dump_enabled:
            if self.api_register is not None and getattr(self.api_register, "all_api_registered", False):
                self.api_register.restore_all_api()
            return
        preprocess_func()
        super()._register_api_hook()
        script_wrapper.set_current_service(self)
        wrap_script_func()
        redirect_wait()

    def _sync_api_hook_state(self, old_need_api_hook, old_dump_enabled):
        if self.api_register is None:
            return
        api_registered = getattr(self.api_register, "all_api_registered", False)
        if not self._is_dump_enabled:
            if api_registered:
                self.api_register.restore_all_api()
            return
        if not self._is_need_api_hook:
            if api_registered:
                self.api_register.restore_all_api()
            return
        if old_need_api_hook and old_dump_enabled and api_registered:
            return
        self._register_api_hook()

    def _register_module_hook(self):
        ModuleProcessor.enable_module_dump = True
        ModuleProcessor.module_dump_level = self.config.level
        self.module_processor.register_module_hook(self.model, self.build_hook)
        self.logger.info_on_rank_0(f"The module {self.config.task} hook function is successfully mounted to the model.")
        # validate load modules against model's named_modules
        tensor_loader = getattr(self.module_processor, 'tensor_loader', None)
        if tensor_loader:
            if isinstance(self.model, (list, tuple)):
                for model in self.model:
                    tensor_loader.validate_modules(model)
            else:
                tensor_loader.validate_modules(self.model)

    def _reset_status(self):
        super()._reset_status()
        ModuleProcessor.reset_module_stats()
        HOOKModule.reset_module_stats()
        reset_dist_collect_func()

    def step(self):
        """Pytorch step flow.

        Load-specific: once should_stop_service is set, the generic step() returns
        before _reset_status, so the module call counter would keep accumulating
        across steps and the load-side forward names (forward.N) would drift away
        from the source dump naming. Reset the counter at the step boundary so
        the load override stays call-index aligned in late steps. The dump path
        is unaffected: after should_stop_service the dump hooks return at the
        Runtime gate before touching the counter.
        """
        super().step()
        if self.should_stop_service:
            load_config = getattr(self.config, 'load_config', None)
            if load_config and load_config.is_enabled:
                ModuleProcessor.module_count = {}
