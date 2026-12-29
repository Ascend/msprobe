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

import torch


_FLOAT_DTYPES = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
_DOUBLE_SAMPLING = {"randn", "randn_like", "normal", "normal_", "log_normal_", "exponential_", "cauchy_"}
_FACTORIES = {"rand", "randn", "randint", "randperm", "rand_like", "randn_like", "randint_like"}


def _input_tensor(name, args, kwargs):
    if name in _FACTORIES:
        if name.endswith("_like"):
            return args[0] if args else kwargs.get("input")
        return None
    # torch.normal takes its output dtype from mean, or from std for a scalar mean.
    for value in (*args, kwargs.get("input"), kwargs.get("mean"), kwargs.get("std")):
        if isinstance(value, torch.Tensor):
            return value
    return None


def _device(device, reference):
    if device is not None:
        return torch.device(device)
    if reference is not None:
        return reference.device
    if hasattr(torch, "get_default_device"):
        return torch.get_default_device()
    return torch.empty(0).device


def _to_cpu(value, promote):
    if not isinstance(value, torch.Tensor):
        return value
    dtype = torch.float64 if promote and value.dtype in _FLOAT_DTYPES else value.dtype
    return value.cpu().to(dtype=dtype)


def _sample_like(name, func, args, options):
    # *_like only needs the template's shape and layout, not a copy of its data.
    if options.get("generator") is None or hasattr(getattr(torch.ops.aten, name), "generator"):
        return func(*args, **options)
    # Older PyTorch releases don't accept generator= on *_like. Borrow the
    # default CPU stream only for this call, restoring it even on failure.
    generator = options.pop("generator")
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        result = func(*args, **options)
        generator.set_state(torch.get_rng_state())
    return result


def _finish(sample, device, dtype, destination):
    requires_grad = sample.is_leaf and sample.requires_grad
    if requires_grad:
        sample = sample.detach()
    # Direct FP64 -> FP16 rounding differs between x86 and Arm.
    if dtype == torch.float16 and sample.dtype == torch.float64:
        sample = sample.float()
    sample = sample.to(dtype=dtype)
    if destination is None:
        result = sample.to(device=device)
    else:
        if destination.shape != sample.shape:
            destination.resize_(sample.shape)
        result = destination.copy_(sample)
    if requires_grad:
        result.requires_grad_()
    return result


class CpuRandom:
    """Run the configured PyTorch random APIs on independent CPU streams per output device."""

    def __init__(self, seed):
        self.seed = seed
        self.generators = {}

    def _generator(self, device):
        if device.type == "cpu":
            device = torch.device("cpu")
        elif device.index is None:
            device = torch.device(device.type, getattr(torch, device.type).current_device())
        if device in self.generators:
            return self.generators[device]
        return self.generators.setdefault(device, torch.Generator(device="cpu").manual_seed(self.seed))

    def run(self, name, func, args, kwargs, enhanced):
        source = _input_tensor(name, args, kwargs)
        inplace = name.endswith("_")
        destination = source if inplace else kwargs.get("out")
        reference = destination if destination is not None else source
        device = _device(kwargs.get("device"), reference)
        dtype = kwargs.get("dtype") or (reference.dtype if reference is not None else torch.get_default_dtype())
        if device.type not in ("cpu", "cuda", "npu") or not isinstance(dtype, torch.dtype):
            return func(*args, **kwargs)
        if dtype.is_complex or (dtype.is_floating_point and dtype not in _FLOAT_DTYPES):
            return func(*args, **kwargs)
        if destination is not None:
            if (
                dtype != destination.dtype
                or device.type != destination.device.type
                or (device.index is not None and device.index != destination.device.index)
            ):
                # Let PyTorch diagnose incompatible device/dtype arguments for out=.
                return func(*args, **kwargs)
            device = destination.device

        options = kwargs.copy()
        generator = options.get("generator")
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("seed_all(use_cpu=True) requires a CPU generator or no explicit generator.")
        if generator is None and not enhanced:
            options["generator"] = self._generator(device)
        # In enhanced mode the wrapper already restores the default CPU RNG before each call.
        promote = name in _DOUBLE_SAMPLING and dtype in _FLOAT_DTYPES
        if name in _FACTORIES or (name == "normal" and source is None):
            options["device"] = "cpu"
            if promote:
                options["dtype"] = torch.float64
        if destination is not None:
            buffer = torch.empty_like(destination, device="cpu", dtype=torch.float64 if promote else dtype)
            if inplace:
                args = (buffer, *args[1:])
            else:
                options["out"] = buffer.requires_grad_(destination.requires_grad)
        if name.endswith("_like"):
            sample = _sample_like(name, func, args, options)
        else:
            cpu_args = tuple(_to_cpu(arg, promote) for arg in args)
            cpu_options = {k: _to_cpu(v, promote) for k, v in options.items()}
            sample = func(*cpu_args, **cpu_options)
        return _finish(sample, device, dtype if promote else sample.dtype, destination)
