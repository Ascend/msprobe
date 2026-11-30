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

from msprobe.core.common.inplace_op_checker import InplaceOpChecker


class TestInplaceOpChecker(unittest.TestCase):
    def test_check_known_apis_in_each_category(self):
        self.assertTrue(InplaceOpChecker.check("all_reduce"))
        self.assertTrue(InplaceOpChecker.check("all_reduce", category=InplaceOpChecker.OP_DISTRIBUTED))
        self.assertFalse(InplaceOpChecker.check("all_reduce", category=InplaceOpChecker.OP_TENSOR))

        self.assertTrue(InplaceOpChecker.check("relu_", category=InplaceOpChecker.OP_FUNCTIONAL))
        self.assertTrue(InplaceOpChecker.check("add_", category=InplaceOpChecker.OP_TENSOR))
        self.assertTrue(InplaceOpChecker.check("dropout_", category=InplaceOpChecker.OP_TORCH))

    def test_check_unknown_api_or_category(self):
        self.assertFalse(InplaceOpChecker.check("not_an_inplace_op"))
        self.assertFalse(InplaceOpChecker.check("all_reduce", category="unknown"))

    def test_load_ops_fills_all_categories(self):
        fake_ops = {
            "inplace_functional_op": ["functional_op"],
            "inplace_tensor_op": ["tensor_op"],
            "inplace_torch_op": ["torch_op"],
            "inplace_distributed_op": ["distributed_op"],
        }
        with patch.object(InplaceOpChecker, "INPLACE_OPS_DICT", None), \
                patch("msprobe.core.common.inplace_op_checker.load_yaml", return_value=fake_ops):
            InplaceOpChecker.load_ops()

            self.assertEqual(InplaceOpChecker.INPLACE_OPS_DICT[InplaceOpChecker.OP_FUNCTIONAL], ["functional_op"])
            self.assertEqual(InplaceOpChecker.INPLACE_OPS_DICT[InplaceOpChecker.OP_TENSOR], ["tensor_op"])
            self.assertEqual(InplaceOpChecker.INPLACE_OPS_DICT[InplaceOpChecker.OP_TORCH], ["torch_op"])
            self.assertEqual(InplaceOpChecker.INPLACE_OPS_DICT[InplaceOpChecker.OP_DISTRIBUTED], ["distributed_op"])
