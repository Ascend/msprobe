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

import numpy as np

from cmp_utils.constant.compare_error import CompareError
from format_manager.builtin_format_convert import convert_HWCN_to_NCHW
from format_manager.builtin_format_convert import convert_HWCN_to_NHWC
from format_manager.builtin_format_convert import convert_NC1HWC0_to_HWCN
from format_manager.builtin_format_convert import convert_NC1HWC0_to_NCHW
from format_manager.builtin_format_convert import convert_NC1HWC0_to_NHWC
from format_manager.builtin_format_convert import convert_NCHW_to_NHWC
from format_manager.builtin_format_convert import convert_NDC1HWC0_to_NCDHW
from format_manager.builtin_format_convert import convert_NDC1HWC0_to_ND
from format_manager.builtin_format_convert import convert_NHWC_to_HWCN
from format_manager.builtin_format_convert import convert_NHWC_to_NCHW


class TestFourDimensionFormatConvert(unittest.TestCase):
    def test_hwcn_to_nchw(self):
        array = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
        result = convert_HWCN_to_NCHW.convert([2, 3, 4, 5], [5, 4, 2, 3], array)
        np.testing.assert_array_equal(result, array.transpose(3, 2, 0, 1))

    def test_hwcn_to_nhwc(self):
        array = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
        result = convert_HWCN_to_NHWC.convert([2, 3, 4, 5], [5, 2, 3, 4], array)
        np.testing.assert_array_equal(result, array.transpose(3, 0, 1, 2))

    def test_nhwc_to_nchw(self):
        array = np.arange(5 * 2 * 3 * 4).reshape(5, 2, 3, 4)
        result = convert_NHWC_to_NCHW.convert([5, 2, 3, 4], [5, 4, 2, 3], array)
        np.testing.assert_array_equal(result, array.transpose(0, 3, 1, 2))

    def test_nhwc_to_hwcn(self):
        array = np.arange(5 * 2 * 3 * 4).reshape(5, 2, 3, 4)
        result = convert_NHWC_to_HWCN.convert([5, 2, 3, 4], [2, 3, 4, 5], array)
        np.testing.assert_array_equal(result, array.transpose(1, 2, 3, 0))

    def test_nchw_to_nhwc(self):
        array = np.arange(5 * 4 * 2 * 3).reshape(5, 4, 2, 3)
        result = convert_NCHW_to_NHWC.convert([5, 4, 2, 3], [5, 2, 3, 4], array)
        np.testing.assert_array_equal(result, array.transpose(0, 2, 3, 1))

    def test_nchw_nhwc_round_trip(self):
        array = np.arange(5 * 4 * 2 * 3).reshape(5, 4, 2, 3)
        nhwc = convert_NCHW_to_NHWC.convert([5, 4, 2, 3], [5, 2, 3, 4], array)
        restored = convert_NHWC_to_NCHW.convert([5, 2, 3, 4], [5, 4, 2, 3], nhwc)
        np.testing.assert_array_equal(restored, array)


class TestNC1HWC0FormatConvert(unittest.TestCase):
    def setUp(self):
        self.source_shape = [2, 2, 2, 2, 2]
        self.array = np.arange(np.prod(self.source_shape)).reshape(self.source_shape)

    def test_nc1hwc0_to_nchw(self):
        result = convert_NC1HWC0_to_NCHW.convert(self.source_shape, [2, 4, 2, 2], self.array)
        expected = self.array.transpose(0, 1, 4, 2, 3).reshape(2, 4, 2, 2)
        np.testing.assert_array_equal(result, expected)

    def test_nc1hwc0_to_nhwc(self):
        result = convert_NC1HWC0_to_NHWC.convert(self.source_shape, [2, 2, 2, 4], self.array)
        expected = self.array.transpose(0, 2, 3, 1, 4).reshape(2, 2, 2, 4)
        np.testing.assert_array_equal(result, expected)

    def test_nc1hwc0_to_hwcn(self):
        result = convert_NC1HWC0_to_HWCN.convert(self.source_shape, [2, 2, 4, 2], self.array)
        expected = self.array.transpose(2, 3, 1, 4, 0).reshape(2, 2, 4, 2)
        np.testing.assert_array_equal(result, expected)

    def test_nc1hwc0_to_nchw_with_invalid_shape_then_raise(self):
        with self.assertRaises(CompareError) as ctx:
            convert_NC1HWC0_to_NCHW.convert([2, 2, 2], [], self.array)
        self.assertEqual(ctx.exception.args[0], CompareError.MSACCUCMP_INDEX_OUT_OF_BOUNDS_ERROR)


class TestNDC1HWC0FormatConvert(unittest.TestCase):
    def setUp(self):
        self.source_shape = [2, 2, 2, 2, 2, 2]
        self.array = np.arange(np.prod(self.source_shape)).reshape(self.source_shape)

    def test_ndc1hwc0_to_ncdhw(self):
        result = convert_NDC1HWC0_to_NCDHW.convert(self.source_shape, [2, 4, 2, 2, 2], self.array)
        expected = self.array.transpose(0, 2, 5, 1, 3, 4).reshape(2, 4, 2, 2, 2)
        np.testing.assert_array_equal(result, expected)

    def test_ndc1hwc0_to_nd_with_five_dimension_shape(self):
        result = convert_NDC1HWC0_to_ND.convert(self.source_shape, [2, 4, 2, 2, 2], self.array)
        expected = self.array.transpose(0, 2, 5, 1, 3, 4).reshape(2, 4, 2, 2, 2)
        np.testing.assert_array_equal(result, expected)

    def test_ndc1hwc0_to_nd_with_other_shape_returns_ncdhw(self):
        result = convert_NDC1HWC0_to_ND.convert(self.source_shape, [2, 2, 2, 2], self.array)
        expected = self.array.transpose(0, 2, 5, 1, 3, 4).reshape(2, 4, 2, 2, 2)
        np.testing.assert_array_equal(result, expected)

    def test_ndc1hwc0_to_ncdhw_with_invalid_shape_then_raise(self):
        with self.assertRaises(CompareError) as ctx:
            convert_NDC1HWC0_to_NCDHW.convert([2, 2, 2], [], self.array)
        self.assertEqual(ctx.exception.args[0], CompareError.MSACCUCMP_INDEX_OUT_OF_BOUNDS_ERROR)
