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

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from msprobe.pytorch import seed_all
from msprobe.pytorch.common.utils import remove_dropout


CASES = (
    ("dropout", torch.nn.Dropout, (2, 3)),
    ("dropout2d", torch.nn.Dropout2d, (2, 3, 4, 4)),
    ("dropout3d", torch.nn.Dropout3d, (2, 3, 4, 4, 4)),
)


class TestRemoveDropout(unittest.TestCase):
    def setUp(self):
        for name, _, _ in CASES:
            self.addCleanup(setattr, F, name, getattr(F, name))

    @patch("msprobe.pytorch.common.utils.set_reproducibility")
    def test_seed_all_with_keyword_input(self, _):
        seed_all(seed=1234, mode=True, rm_dropout=False)
        for name, _, shape in CASES:
            x = torch.ones(shape)
            self.assertTrue(torch.equal(getattr(F, name)(input=x, p=1.), torch.zeros_like(x)))

        seed_all(seed=1234, mode=True, rm_dropout=True)
        for name, module, shape in CASES:
            with self.subTest(name=name):
                x = torch.ones(shape, requires_grad=True)
                func = getattr(F, name)
                y = func(input=x, p=1., training=True)
                self.assertTrue(torch.equal(y, torch.ones_like(x)))
                y.sum().backward()
                self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))
                self.assertTrue(torch.equal(func(x, 1., True, False), x))
                self.assertTrue(torch.equal(module(p=1.)(input=x), x))

    def test_inplace_and_probability_validation(self):
        remove_dropout()
        for name, _, shape in CASES:
            with self.subTest(name=name):
                func = getattr(F, name)
                x = torch.ones(shape)
                self.assertIs(func(input=x, p=1., training=True, inplace=True), x)
                self.assertTrue(torch.equal(x, torch.ones_like(x)))
                for p in (-0.1, 1.1):
                    with self.assertRaises(ValueError):
                        func(input=x, p=p)

    def test_tensor_override_receives_zero_probability(self):
        class TensorOverride(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return func, kwargs

        remove_dropout()
        x = torch.ones(2, 3).as_subclass(TensorOverride)
        for name, _, _ in CASES:
            with self.subTest(name=name):
                func = getattr(F, name)
                called, options = func(input=x, p=0.75, training=False, inplace=True)
                self.assertIs(called, func)
                self.assertEqual(options, {"p": 0.0, "training": False, "inplace": True})
