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
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from msprobe.core.common.exceptions import MsprobeException
from msprobe.pytorch import random_save, seed_all
from msprobe.pytorch.reproducibility.cpu_random import CpuRandom, _sample_like
from msprobe.pytorch.reproducibility.random_api_processor import GlobalRandomApiProcessor


class TestCpuRandom(unittest.TestCase):
    DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)

    def setUp(self):
        self.processor = GlobalRandomApiProcessor()
        self.addCleanup(self.processor._set_state, self.processor._get_state())
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.addCleanup(self.processor.unpatch)

    def test_default_and_disable_restore_native_apis(self):
        original = torch.randn, torch.Tensor.normal_, random.random, np.random.rand
        seed_all(42)
        self.assertEqual(original, (torch.randn, torch.Tensor.normal_, random.random, np.random.rand))
        seed_all(42, use_cpu=True)
        self.assertIsNot(original[0], torch.randn)
        self.assertIsNot(original[1], torch.Tensor.normal_)
        self.assertIs(original[2], random.random)
        self.assertIs(original[3], np.random.rand)
        seed_all(42)
        self.assertEqual(original, (torch.randn, torch.Tensor.normal_, random.random, np.random.rand))

    def test_invalid_flag_does_not_reseed(self):
        state = torch.get_rng_state()
        with self.assertRaises(MsprobeException):
            seed_all(42, use_cpu=1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_default_reseed_exits_enhanced_mode(self):
        native = torch.randn, random.random, np.random.rand
        seed_all(42, is_enhanced=True)
        self.assertTrue(torch.equal(torch.randn(33), torch.randn(33)))
        seed_all(43)
        self.assertEqual(native, (torch.randn, random.random, np.random.rand))
        self.assertFalse(torch.equal(torch.randn(33), torch.randn(33)))

    def test_reenable_after_external_wrapper_is_removed(self):
        native = torch.randn
        self.addCleanup(setattr, torch, "randn", native)
        seed_all(42, use_cpu=True)

        # An independent wrapper may have the same __wrapped__ as ours.
        @functools.wraps(native)
        def external(*args, **kwargs):
            return native(*args, **kwargs)

        torch.randn = external
        seed_all(42)
        self.assertIs(torch.randn, external)
        self.assertNotIn(("torch_random", "randn"), self.processor._original_funcs)

        torch.randn = native
        seed_all(42, use_cpu=True)
        self.assertIsNot(torch.randn, native)
        expected = native(33, dtype=torch.float64, generator=torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(torch.randn(33), expected.float()))
        seed_all(42)
        self.assertIs(torch.randn, native)

    def test_reenable_with_external_wrapper_still_installed(self):
        native = torch.randn
        self.addCleanup(setattr, torch, "randn", native)
        seed_all(42, use_cpu=True)
        wrapped = torch.randn

        @functools.wraps(wrapped)
        def external(*args, **kwargs):
            return wrapped(*args, **kwargs)

        torch.randn = external
        seed_all(42)
        self.assertIs(torch.randn, external)
        self.assertNotIn(("torch_random", "randn"), self.processor._original_funcs)
        seed_all(42, use_cpu=True)
        sampler = self.processor.cpu_random
        with patch.object(sampler, "run", wraps=sampler.run) as run:
            torch.randn(33)
            run.assert_called_once()
        seed_all(42)
        self.assertIs(torch.randn, external)

    def test_normal_uses_double_and_rounds_on_cpu(self):
        native = torch.randn
        for dtype in self.DTYPES:
            for shape in [(), (0,), (7,), (16,), (17, 31), (1024, 1024)]:
                with self.subTest(dtype=dtype, shape=shape):
                    base = native(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(42))
                    expected = base.float().half() if dtype == torch.float16 else base.to(dtype)
                    seed_all(42, use_cpu=True)
                    actual = torch.randn(size=shape, dtype=dtype)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertTrue(torch.equal(actual, expected))

    def test_uniform_and_integer_ranges(self):
        seed_all(42, use_cpu=True)
        for dtype in self.DTYPES:
            sample = torch.rand(65537, dtype=dtype)
            self.assertTrue(((sample >= 0) & (sample < 1)).all())
        self.assertEqual(torch.randint(5, (3,)).dtype, torch.int64)
        self.assertEqual(torch.randperm(8).dtype, torch.int64)
        self.assertEqual(torch.empty(64).random_(3).max().item(), 2)

    def test_all_configured_torch_apis_and_order(self):
        x = torch.full((3, 17), 0.25, dtype=torch.float32)
        ops = {
            "torch.bernoulli": lambda: torch.bernoulli(x),
            "torch.multinomial": lambda: torch.multinomial(x, 7, replacement=True),
            "torch.normal": lambda: torch.normal(mean=x, std=0.5),
            "torch.poisson": lambda: torch.poisson(x),
            "torch.rand": lambda: torch.rand(x.shape),
            "torch.rand_like": lambda: torch.rand_like(x.T),
            "torch.randint": lambda: torch.randint(-8, 8, x.shape),
            "torch.randint_like": lambda: torch.randint_like(x, 8),
            "torch.randn": lambda: torch.randn(x.shape),
            "torch.randn_like": lambda: torch.randn_like(x.T),
            "torch.randperm": lambda: torch.randperm(17),
            "Tensor.bernoulli_": lambda: torch.empty_like(x).bernoulli_(0.25),
            "Tensor.cauchy_": lambda: torch.empty_like(x).cauchy_(),
            "Tensor.exponential_": lambda: torch.empty_like(x).exponential_(),
            "Tensor.geometric_": lambda: torch.empty_like(x).geometric_(0.25),
            "Tensor.log_normal_": lambda: torch.empty_like(x).log_normal_(),
            "Tensor.multinomial": lambda: x.multinomial(3),
            "Tensor.normal_": lambda: torch.empty_like(x).normal_(),
            "Tensor.random_": lambda: torch.empty_like(x).random_(17),
            "Tensor.uniform_": lambda: torch.empty_like(x).uniform_(),
        }
        listed = self.processor.api_dict
        expected = {f"torch.{name}" for name in listed["torch_random"]}
        expected.update(f"Tensor.{name}" for name in listed["tensor_random"])
        self.assertEqual(set(ops), expected)
        seed_all(42, use_cpu=True, is_enhanced=True)
        first = {name: op() for name, op in ops.items()}
        for name in reversed(ops):
            with self.subTest(api=name):
                self.assertTrue(torch.equal(first[name], ops[name]()))

    def test_independent_device_generators_without_hardware(self):
        sampler = CpuRandom(42)
        devices = [torch.device("cpu"), torch.device("cuda:0"), torch.device("cuda:1")]
        first = [torch.rand(37, generator=sampler._generator(device)) for device in devices]
        second = [torch.rand(37, generator=sampler._generator(device)) for device in reversed(devices)]
        self.assertTrue(all(torch.equal(first[0], t) for t in first))
        self.assertTrue(all(torch.equal(second[0], t) for t in second))
        self.assertFalse(torch.equal(first[0], second[0]))
        with patch.object(torch.cuda, "current_device", return_value=1):
            self.assertIs(sampler._generator(torch.device("cuda")), sampler._generator(devices[-1]))

    def test_reseed_and_mode_transitions(self):
        seed_all(42, use_cpu=True)
        draws = [torch.randn(33) for _ in range(2)]
        self.assertFalse(torch.equal(*draws))
        seed_all(42, use_cpu=True)
        for sample in draws:
            self.assertTrue(torch.equal(sample, torch.randn(33)))

        seed_all(42, mode=True, is_enhanced=True, use_cpu=True)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        first = torch.randn(33)
        torch.rand(11)
        self.assertTrue(torch.equal(first, torch.randn(33)))
        self.assertEqual(random.random(), random.random())
        self.assertEqual(np.random.rand(), np.random.rand())
        seed_all(43, is_enhanced=True, use_cpu=True)
        self.assertFalse(torch.equal(first, torch.randn(33)))
        seed_all(42, use_cpu=True)
        self.assertTrue(torch.equal(first, torch.randn(33)))
        self.assertFalse(torch.equal(first, torch.randn(33)))

    def test_explicit_cpu_generator_advances_independently(self):
        g = torch.Generator().manual_seed(123)
        seed_all(42, use_cpu=True)
        first = torch.randn(37, generator=g)
        self.assertFalse(torch.equal(first, torch.randn(37, generator=g)))
        self.assertTrue(torch.equal(first, torch.randn(37, generator=g.manual_seed(123))))
        implicit = torch.randn(37)
        seed_all(42, use_cpu=True)
        self.assertTrue(torch.equal(implicit, torch.randn(37)))

    def test_legacy_like_restores_default_rng(self):
        g = torch.Generator().manual_seed(123)
        start = torch.get_rng_state()
        with patch.object(torch.ops.aten, "rand_like", object()):
            sample = _sample_like("rand_like", torch.rand_like, (torch.empty(5),), {"generator": g})
        self.assertTrue(torch.equal(torch.get_rng_state(), start))
        self.assertTrue(torch.equal(sample, torch.rand(5, generator=torch.Generator().manual_seed(123))))

    def test_like_overrides_and_output_identity(self):
        seed_all(42, use_cpu=True, is_enhanced=True)
        x = torch.empty(7, 5, dtype=torch.float16).T
        sample = torch.randn_like(input=x, dtype=torch.float32)
        self.assertEqual(sample.dtype, torch.float32)
        self.assertEqual(sample.stride(), x.stride())
        self.assertIs(x.normal_(), x)
        self.assertTrue(torch.equal(x, sample.half()))
        self.assertIs(torch.randn(x.shape, out=x), x)
        self.assertTrue(torch.equal(x, sample.half()))
        out = torch.empty(0)
        self.assertIs(torch.rand(4, 5, out=out), out)
        self.assertEqual(out.shape, (4, 5))
        with self.assertRaises(RuntimeError):
            torch.randn(4, 5, out=out, dtype=torch.float16)

    def test_gradients_and_tensor_normal(self):
        native_normal = torch.normal
        seed_all(42, use_cpu=True)
        leaf = torch.randn(17, requires_grad=True)
        self.assertTrue(leaf.is_leaf and leaf.requires_grad)
        with self.assertRaises(RuntimeError):
            leaf.normal_()
        with torch.no_grad():
            self.assertIs(leaf.normal_(), leaf)
        std = torch.ones_like(leaf, requires_grad=True)
        # Match native normal.Tensor_Tensor autograd for both tensor arguments.
        expected = torch.autograd.grad(native_normal(leaf, std).sum(), (leaf, std))
        actual = torch.autograd.grad(torch.normal(std=std, mean=leaf).sum(), (leaf, std))
        for grad, reference in zip(actual, expected):
            self.assertTrue(torch.equal(grad, reference))

    def test_scalar_normal_with_size_and_tensor_options(self):
        reference = torch.normal(
            0., 1., (2, 3), generator=torch.Generator().manual_seed(42), device="cpu", dtype=torch.float64
        )
        seed_all(42, use_cpu=True)
        sample = torch.normal(0., 1., (2, 3))
        self.assertEqual(sample.dtype, torch.get_default_dtype())
        self.assertTrue(torch.equal(sample, reference.to(sample.dtype)))
        seed_all(42, use_cpu=True)
        half = torch.normal(mean=0., std=1., size=(2, 3), device="cpu", dtype=torch.float16)
        self.assertEqual(half.dtype, torch.float16)
        self.assertTrue(torch.equal(half, reference.float().half()))

    def test_failures_restore_enhanced_snapshot(self):
        seed_all(42, use_cpu=True, is_enhanced=True)
        state = torch.get_rng_state()

        def failing(*args, **kwargs):
            torch.default_generator.manual_seed(123)
            raise RuntimeError("failed")

        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.processor._create_wrapper("randn", "torch_random", failing)(3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_random_save_can_be_enabled_and_disabled_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            seed_all(42, use_cpu=True)
            random_save(directory)
            sample = torch.randn(17)
            self.assertEqual(self.processor.api_count["torch_random.randn"], 1)
            self.processor.unsave_random_api()
            self.assertFalse(torch.equal(sample, torch.randn(17)))
            seed_all(42, use_cpu=True)
            self.assertTrue(torch.equal(sample, torch.randn(17)))

    def test_other_device_types_are_left_to_pytorch(self):
        seed_all(42, use_cpu=True)
        self.assertEqual(torch.randn(3, device="meta").device.type, "meta")
        self.assertEqual(torch.rand_like(torch.empty(3, device="meta")).device.type, "meta")
        self.assertEqual(torch.randn_like(torch.empty(3, device="meta"), device="cpu").device.type, "cpu")
