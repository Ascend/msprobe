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
from msprobe.core.common.const import Const
from msprobe.core.common.file_utils import check_file_or_directory_path
from msprobe.core.common.file_utils import save_npy


class FrameworkDescriptor:
    def __get__(self, instance, owner):
        if owner._framework is None:
            owner.import_framework()
        return owner._framework


class FmkAdp:
    fmk = Const.PT_FRAMEWORK
    supported_fmk = [Const.PT_FRAMEWORK, Const.MS_FRAMEWORK]
    supported_dtype_list = ["bfloat16", "float16", "float32", "float64"]
    _framework = None
    framework = FrameworkDescriptor()

    @classmethod
    def import_framework(cls):
        if cls.fmk == Const.PT_FRAMEWORK:
            import torch

            cls._framework = torch
        elif cls.fmk == Const.MS_FRAMEWORK:
            import mindspore

            cls._framework = mindspore
        else:
            # pylint: disable-next=broad-exception-raised
            raise Exception(f"init framework adapter error, not in {cls.supported_fmk}")

    @classmethod
    def set_fmk(cls, fmk=Const.PT_FRAMEWORK):
        if fmk not in cls.supported_fmk:
            # pylint: disable-next=broad-exception-raised
            raise Exception(f"init framework adapter error, not in {cls.supported_fmk}")
        cls.fmk = fmk
        cls._framework = None  # 重置框架，以便下次访问时重新导入

    @classmethod
    def get_rank(cls):
        if cls.fmk == Const.PT_FRAMEWORK:
            return cls.framework.distributed.get_rank()
        return cls.framework.communication.get_rank()

    @classmethod
    def get_rank_id(cls):
        if cls.is_initialized():
            return cls.get_rank()
        return 0

    @classmethod
    def is_initialized(cls):
        if cls.fmk == Const.PT_FRAMEWORK:
            return cls.framework.distributed.is_initialized()
        return cls.framework.communication.GlobalComm.INITED

    @classmethod
    def is_nn_module(cls, module):
        if cls.fmk == Const.PT_FRAMEWORK:
            return isinstance(module, cls.framework.nn.Module)
        return isinstance(module, cls.framework.nn.Cell)

    @classmethod
    def is_tensor(cls, tensor):
        if cls.fmk == Const.PT_FRAMEWORK:
            return isinstance(tensor, cls.framework.Tensor)
        return isinstance(tensor, cls.framework.Tensor)

    @classmethod
    def process_tensor(cls, tensor, func):
        if cls.fmk == Const.PT_FRAMEWORK:
            if not tensor.is_floating_point() or tensor.dtype == cls.framework.float64:
                tensor = tensor.float()
            return float(func(tensor))
        return float(func(tensor).asnumpy())

    @classmethod
    def tensor_max(cls, tensor):
        return cls.process_tensor(tensor, lambda x: x.max())

    @classmethod
    def tensor_min(cls, tensor):
        return cls.process_tensor(tensor, lambda x: x.min())

    @classmethod
    def tensor_mean(cls, tensor):
        return cls.process_tensor(tensor, lambda x: x.mean())

    @classmethod
    def tensor_norm(cls, tensor):
        return cls.process_tensor(tensor, lambda x: x.norm())

    @classmethod
    def save_tensor(cls, tensor, filepath):
        if cls.fmk == Const.PT_FRAMEWORK:
            tensor_npy = tensor.cpu().detach().float().numpy()
        else:
            tensor_npy = tensor.asnumpy()
        save_npy(tensor_npy, filepath)

    @classmethod
    def dtype(cls, dtype_str):
        if dtype_str not in cls.supported_dtype_list:
            raise Exception(  # pylint: disable=broad-exception-raised
                f"{dtype_str} is not supported by adapter, not in {cls.supported_dtype_list}"
            )
        return getattr(cls.framework, dtype_str)

    @classmethod
    def named_parameters(cls, module):
        if cls.fmk == Const.PT_FRAMEWORK:
            if not isinstance(module, cls.framework.nn.Module):
                raise Exception(f"{module} is not a torch.nn.Module")  # pylint: disable=broad-exception-raised
            return module.named_parameters()
        if not isinstance(module, cls.framework.nn.Cell):
            raise Exception(f"{module} is not a mindspore.nn.Cell")  # pylint: disable=broad-exception-raised
        return module.parameters_and_names()

    @classmethod
    def iter_named_modules(cls, model):
        """
        Unified module iterator across frameworks.

        Returns an iterable of (name, module) pairs using framework-specific
        traversal APIs:
        - PyTorch: model.named_modules()
        - MindSpore: model.cells_and_names()
        """
        if cls.fmk == Const.PT_FRAMEWORK:
            if not hasattr(model, "named_modules"):
                raise Exception(f"{model} does not implement named_modules()")  # pylint: disable=broad-exception-raised
            return model.named_modules()
        # MindSpore
        if not hasattr(model, "cells_and_names"):
            raise Exception(f"{model} does not implement cells_and_names()")  # pylint: disable=broad-exception-raised
        return model.cells_and_names()

    @classmethod
    def register_forward_pre_hook(cls, module, hook, with_kwargs=False):
        if cls.fmk == Const.PT_FRAMEWORK:
            if not isinstance(module, cls.framework.nn.Module):
                raise Exception(f"{module} is not a torch.nn.Module")  # pylint: disable=broad-exception-raised
            module.register_forward_pre_hook(hook, with_kwargs=with_kwargs)
        else:
            if not isinstance(module, cls.framework.nn.Cell):
                raise Exception(f"{module} is not a mindspore.nn.Cell")  # pylint: disable=broad-exception-raised
            original_construct = module.construct

            @functools.wraps(original_construct)
            def new_construct(*args, **kwargs):
                if with_kwargs:
                    hook(module, args, kwargs)
                else:
                    hook(module, args)
                return original_construct(*args, **kwargs)

            module.construct = new_construct

    @classmethod
    def load_checkpoint(cls, path, to_cpu=True, weights_only=True):
        check_file_or_directory_path(path, is_strict=not weights_only)
        if cls.fmk == Const.PT_FRAMEWORK:
            try:
                if to_cpu:
                    return cls.framework.load(
                        path,
                        map_location=cls.framework.device("cpu"),
                        weights_only=weights_only,
                    )
                else:
                    return cls.framework.load(path, weights_only=weights_only)
            except Exception as e:
                raise RuntimeError(f"load pt file {path} failed: {e}") from e
        try:
            return cls.framework.load_checkpoint(path)
        except Exception as e:
            raise RuntimeError(f"load checkpoint file {path} failed: {e}") from e

    @classmethod
    def asnumpy(cls, tensor):
        if cls.fmk == Const.PT_FRAMEWORK:
            return tensor.float().numpy()
        return tensor.float().asnumpy()
