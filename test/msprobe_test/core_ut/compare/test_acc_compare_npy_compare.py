# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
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

import unittest
from unittest.mock import patch

import numpy as np
from msprobe.core.common.const import CompareConst
from msprobe.core.compare.algorithm.builtin_algorithm.alg_cosine_similarity import compare as cosine_compare
from msprobe.core.compare.algorithm.builtin_algorithm.alg_euclidean_distance import compare as euc_compare
from msprobe.core.compare.algorithm.builtin_algorithm.alg_five_thousand_error import compare as five_thousand_compare
from msprobe.core.compare.algorithm.builtin_algorithm.alg_max_absolute_error import compare as max_abs_compare
from msprobe.core.compare.algorithm.builtin_algorithm.alg_max_relative_error import compare as max_rel_compare
from msprobe.core.compare.algorithm.builtin_algorithm.alg_one_thousand_error import compare as one_thousand_compare
from msprobe.core.compare.npy_compare import (
    CompareResult,
    ValidateTensor,
    compare_ops_apply,
    error_value_process,
    npy_data_check,
    statistics_data_check,
)
from msprobe.core.compare.utils import get_relative_err


class TestNpyDataCheck(unittest.TestCase):
    def test_data_check_none(self):
        error_flag, error_message = npy_data_check(None, None)
        self.assertTrue(error_flag)
        self.assertEqual(error_message, "Dump file is not ndarray.\n")

    def test_data_check_str(self):
        error_flag, error_message = npy_data_check("", "")
        self.assertTrue(error_flag)
        self.assertEqual(error_message, "Dump file is not ndarray.\n")

    def test_data_check_empty(self):
        error_flag, error_message = npy_data_check(np.array([]), np.array([]))
        self.assertTrue(error_flag)
        self.assertEqual(error_message, "This is empty data, can not compare.\n")

    def test_data_check_scalar(self):
        error_flag, error_message = npy_data_check(np.array(1), np.array(2))
        self.assertTrue(error_flag)
        self.assertEqual(error_message, "This is type of scalar data, can not compare.\n")

    def test_data_check_shape_unmatch(self):
        error_flag, error_message = npy_data_check(np.array([1]), np.array([1, 2]))
        self.assertTrue(error_flag)
        self.assertEqual(error_message, "Shape of NPU and bench Tensor do not match.\n")

    def test_data_check_dtype_unmatch(self):
        error_flag, error_message = npy_data_check(
            np.array([1, 2], dtype=float), np.array([1, 2], dtype=int)
        )
        self.assertTrue(error_flag)
        self.assertEqual(error_message, "Dtype of NPU and bench Tensor do not match. Skipped.\n")

    def test_data_check_nan_inf_mismatch(self):
        error_flag, error_message = npy_data_check(
            np.array([1, np.nan], dtype=float), np.array([1, 2], dtype=float)
        )
        self.assertTrue(error_flag)
        self.assertEqual(error_message, "The positions of inf/nan or signs of inf in NPU and bench Tensor do not match.\n")

    def test_data_check_normal_no_false_positive(self):
        error_flag, error_message = npy_data_check(
            np.array([1, 2], dtype=float), np.array([1, 2], dtype=float)
        )
        self.assertFalse(error_flag)
        self.assertEqual(error_message, "")

    def test_data_check_both_nan_aligned_no_false_positive(self):
        error_flag, error_message = npy_data_check(
            np.array([1, np.nan], dtype=float), np.array([1, np.nan], dtype=float)
        )
        self.assertFalse(error_flag)
        self.assertEqual(error_message, "")

    def test_opposite_infinity_signs_are_rejected(self):
        for dtype in (np.float16, np.float32, np.float64):
            for sign in (-1, 1):
                with self.subTest(dtype=dtype, sign=sign):
                    n_value = np.array([1, sign * np.inf], dtype=dtype)
                    b_value = np.array([1, -sign * np.inf], dtype=dtype)
                    error_flag, error_message = npy_data_check(n_value, b_value)
                    self.assertTrue(error_flag)
                    self.assertIn("sign", error_message)
                    self.assertEqual(n_value[1], sign * np.inf)
                    self.assertEqual(b_value[1], -sign * np.inf)

    def test_aligned_signed_infinities_and_nan_are_normalized(self):
        n_value = np.array([1.0, np.inf, -np.inf, np.nan])
        b_value = n_value.copy()
        self.assertEqual(npy_data_check(n_value, b_value), (False, ""))
        np.testing.assert_array_equal(n_value, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(b_value, [1.0, 0.0, 0.0, 0.0])

    def test_infinity_sign_mismatch_does_not_normalize_other_values(self):
        n_value = np.array([np.inf, -np.inf, np.nan, 2.0])
        b_value = np.array([np.inf, np.inf, np.nan, 2.0])
        original_n, original_b = n_value.copy(), b_value.copy()
        error_flag, _ = npy_data_check(n_value, b_value)
        self.assertTrue(error_flag)
        np.testing.assert_array_equal(n_value, original_n)
        np.testing.assert_array_equal(b_value, original_b)


class TestStatisticsDataCheck(unittest.TestCase):
    def test_statistics_data_check_not_found(self):
        error_flag, error_message = statistics_data_check({"NPU Name": None})
        self.assertTrue(error_flag)
        self.assertEqual(
            error_message, "Dump file not found.\nThis is type of scalar data, can not compare.\n"
        )

    def test_statistics_data_check_shape_mismatch(self):
        error_flag, error_message = statistics_data_check(
            {"NPU Tensor Shape": [1], "Bench Tensor Shape": [2]}
        )
        self.assertTrue(error_flag)
        self.assertEqual(error_message, "Dump file not found.\nTensor shapes do not match.\n")

    def test_statistics_data_check_dtype_mismatch(self):
        error_flag, error_message = statistics_data_check(
            {"NPU Dtype": "torch.float32", "Bench Dtype": "torch.float16"}
        )
        self.assertTrue(error_flag)


class TestValidateTensorScalar(unittest.TestCase):
    def _validate(self, n_value, b_value):
        validate_tensor = ValidateTensor()
        result = validate_tensor.check_tensor(CompareResult(n_value, b_value))
        results, err_msg = compare_ops_apply(
            result.n_value, result.b_value, result.error_flag, result.err_msg,
            column_names=CompareConst.ALL_COMPARE_INDEX,
        )
        return result, results, err_msg

    def test_scalar_nan_mismatch_returns_na(self):
        result, results, err_msg = self._validate(np.array(np.nan), np.array(2.0))
        self.assertTrue(result.error_flag)
        self.assertEqual(len(results), len(CompareConst.ALL_COMPARE_INDEX))
        self.assertEqual(results, [CompareConst.N_A] * len(CompareConst.ALL_COMPARE_INDEX))
        self.assertIn("positions of inf/nan", err_msg)

    def test_scalar_aligned_inf_has_zero_max_error(self):
        result, results, _ = self._validate(np.array(np.inf), np.array(np.inf))
        self.assertFalse(result.error_flag)
        self.assertIn("0-d", result.err_msg)
        compare_ops = dict(zip(CompareConst.ALL_COMPARE_INDEX, results))
        self.assertEqual(compare_ops[CompareConst.MAX_ABS_ERR], 0.0)
        self.assertEqual(compare_ops[CompareConst.MAX_RELATIVE_ERR], 0.0)

    def test_scalar_aligned_nan_has_zero_max_error(self):
        result, results, _ = self._validate(np.array(np.nan), np.array(np.nan))
        self.assertFalse(result.error_flag)
        self.assertIn("0-d", result.err_msg)
        compare_ops = dict(zip(CompareConst.ALL_COMPARE_INDEX, results))
        self.assertEqual(compare_ops[CompareConst.MAX_ABS_ERR], 0.0)
        self.assertEqual(compare_ops[CompareConst.MAX_RELATIVE_ERR], 0.0)

    def test_scalar_dtype_mismatch_is_reported(self):
        result, results, err_msg = self._validate(
            np.array(1.0, dtype=np.float64), np.array(1.0, dtype=np.float32)
        )
        self.assertIn("Dtype of NPU and bench tensor do not match.", result.err_msg)
        self.assertIn("0-d", result.err_msg)
        self.assertIn("Dtype of NPU and bench tensor do not match.", err_msg)
        self.assertIn("0-d", err_msg)
        compare_ops = dict(zip(CompareConst.ALL_COMPARE_INDEX, results))
        self.assertEqual(compare_ops[CompareConst.MAX_ABS_ERR], 0.0)


class TestGetRelativeErr(unittest.TestCase):
    def test_get_relative_err_numpy_input(self):
        result = get_relative_err(np.array([1.0, 2.0]), np.array([1.0, 1.0]))
        self.assertIsInstance(result, np.ndarray)
        np.testing.assert_allclose(result, np.array([0.0, 1.0]))

    def test_get_relative_err_with_zero_denominator(self):
        result = get_relative_err(np.array([0.0, 2.0]), np.array([0.0, 1.0]))
        self.assertFalse(np.isnan(result).any())


class TestErrorValueProcess(unittest.TestCase):
    def test_error_value_process_read_none(self):
        result, err_msg = error_value_process(CompareConst.READ_NONE)
        self.assertEqual(result, CompareConst.UNSUPPORTED)
        self.assertEqual(err_msg, "")

    def test_error_value_process_unreadable(self):
        result, err_msg = error_value_process(CompareConst.UNREADABLE)
        self.assertEqual(result, CompareConst.UNSUPPORTED)
        self.assertEqual(err_msg, "")

    def test_error_value_process_none(self):
        result, err_msg = error_value_process(CompareConst.NONE)
        self.assertEqual(result, CompareConst.UNSUPPORTED)
        self.assertEqual(err_msg, "")

    def test_error_value_process_shape_unmatch(self):
        result, err_msg = error_value_process(CompareConst.SHAPE_UNMATCH)
        self.assertEqual(result, CompareConst.SHAPE_UNMATCH)
        self.assertEqual(err_msg, "")

    def test_error_value_process_nan(self):
        result, err_msg = error_value_process(CompareConst.NAN)
        self.assertEqual(result, CompareConst.N_A)
        self.assertEqual(err_msg, "")

    def test_error_value_process_other(self):
        result, err_msg = error_value_process("abc")
        self.assertEqual(result, CompareConst.N_A)
        self.assertEqual(err_msg, "")


class TestCompareOpsApply(unittest.TestCase):
    def test_scalar_hint_is_not_repeated_per_metric(self):
        hint = CompareConst.ERR_SCALAR_INPUT + " 'Cosine', 'EucDist'. "
        x = np.array(1.)
        self.assertEqual(compare_ops_apply(x, x, False, hint)[1], hint)
        self.assertEqual(compare_ops_apply(x, x, False, "upstream ")[1], "upstream " + CompareConst.ERR_SCALAR_INPUT)
        with patch("msprobe.core.compare.npy_compare.AlgorithmScheduler.get_instance") as scheduler:
            scheduler.return_value.compare.return_value = ([], [hint, hint, "other"])
            self.assertEqual(compare_ops_apply(x, x, False, "")[1], hint + "other")

    def test_compare_ops_apply_normal(self):
        n_value = np.array([1.0, 1.0])
        b_value = np.array([1.0, 1.0])
        results, err_msg = compare_ops_apply(n_value, b_value, False, "")

        self.assertEqual(len(results), len(CompareConst.BUILTIN_COMPARE_COLUMNS))
        self.assertEqual(err_msg, "")
        self.assertEqual(results[0], 1.0)
        self.assertEqual(results[1], 0.0)
        self.assertEqual(results[2], 0.0)
        self.assertEqual(results[3], 0.0)
        self.assertEqual(results[4], 1.0)
        self.assertEqual(results[5], 1.0)

    def test_compare_ops_apply_numpy_input(self):
        n_value = np.array([1.0, 1.0])
        b_value = np.array([1.0, 1.0])
        results, err_msg = compare_ops_apply(n_value, b_value, False, "")

        self.assertEqual(len(results), len(CompareConst.BUILTIN_COMPARE_COLUMNS))
        self.assertEqual(results[0], 1.0)

    def test_compare_ops_apply_with_error_flag(self):
        results, err_msg = compare_ops_apply(
            CompareConst.SHAPE_UNMATCH, CompareConst.SHAPE_UNMATCH, True, ""
        )
        self.assertEqual(len(results), len(CompareConst.BUILTIN_COMPARE_COLUMNS))
        for r in results:
            self.assertEqual(r, CompareConst.SHAPE_UNMATCH)


class TestCosineAlgorithm(unittest.TestCase):
    def test_cosine_normal(self):
        n_value = np.array([1.0, 2.0])
        b_value = np.array([1.0, 2.0])
        result, err_msg = cosine_compare(n_value, b_value)
        self.assertEqual(result, 1.0)
        self.assertEqual(err_msg, "")

    def test_cosine_0d_tensor(self):
        n_value = np.array(1.0)
        b_value = np.array(1.0)
        result, err_msg = cosine_compare(n_value, b_value)
        self.assertEqual(result, CompareConst.UNSUPPORTED)
        self.assertIn("0-d tensor", err_msg)

    def test_cosine_length_1(self):
        n_value = np.array([1.0])
        b_value = np.array([1.0])
        result, err_msg = cosine_compare(n_value, b_value)
        self.assertEqual(result, CompareConst.UNSUPPORTED)
        self.assertIn("length 1", err_msg)

    def test_cosine_all_zero_npu(self):
        n_value = np.array([0.0, 0.0])
        b_value = np.array([1.0, 2.0])
        result, err_msg = cosine_compare(n_value, b_value)
        self.assertEqual(result, CompareConst.NAN)
        self.assertIn("Zero in npu", err_msg)

    def test_cosine_all_zero_bench(self):
        n_value = np.array([1.0, 2.0])
        b_value = np.array([0.0, 0.0])
        result, err_msg = cosine_compare(n_value, b_value)
        self.assertEqual(result, CompareConst.NAN)
        self.assertIn("Zero in Bench", err_msg)

    def test_cosine_both_zero(self):
        n_value = np.array([0.0, 0.0])
        b_value = np.array([0.0, 0.0])
        result, err_msg = cosine_compare(n_value, b_value)
        self.assertEqual(result, 1.0)
        self.assertEqual(err_msg, "")

    def test_cosine_float16_distinct_vectors(self):
        n_value = np.array([1.0, 0.0], dtype=np.float16)
        b_value = np.array([0.0, 1.0], dtype=np.float16)
        result, err_msg = cosine_compare(n_value, b_value)
        self.assertEqual(result, 0.0)
        self.assertEqual(err_msg, "")

    def test_cosine_large_finite_vectors(self):
        cases = (
            ([1e200, 1e200], [1e200, 1e200], 1.0),
            ([1e308, 1e308], [-1e308, -1e308], -1.0),
            ([1e308, 0.0], [0.0, 1e308], 0.0),
            ([1e308, 1e308], [1.0, 0.0], 2 ** -0.5),
        )
        for n_value, b_value, expected in cases:
            with self.subTest(n_value=n_value, b_value=b_value):
                with np.errstate(over="raise", invalid="raise"):
                    result, err_msg = cosine_compare(np.array(n_value), np.array(b_value))
                self.assertAlmostEqual(result, expected, places=12)
                self.assertEqual(err_msg, "")

    def test_cosine_small_nonzero_vectors(self):
        for scale in (1e-20, 1e-200, np.finfo(np.float64).tiny):
            for b_direction, expected in (([0.0, 1.0], 0.0), ([-1.0, 0.0], -1.0)):
                with self.subTest(scale=scale, b_direction=b_direction):
                    n_value = np.array([scale, 0.0])
                    b_value = np.array(b_direction) * scale
                    result, err_msg = cosine_compare(n_value, b_value)
                    self.assertEqual(result, expected)
                    self.assertEqual(err_msg, "")

    def test_cosine_independent_of_positive_scaling(self):
        for n_scale, b_scale in ((1e200, 1e-200), (1e-200, 1e200), (1e-200, 1e-200)):
            with self.subTest(n_scale=n_scale, b_scale=b_scale):
                n_value = np.array([3.0, 4.0]) * n_scale
                b_value = np.array([4.0, 3.0]) * b_scale
                result, err_msg = cosine_compare(n_value, b_value)
                self.assertAlmostEqual(result, 0.96, places=12)
                self.assertEqual(err_msg, "")

    def test_cosine_zero_and_small_nonzero_are_not_both_zero(self):
        for n_value, b_value, error in (
            ([0.0, 0.0], [1e-200, 0.0], "Zero in npu"),
            ([1e-200, 0.0], [0.0, 0.0], "Zero in Bench"),
        ):
            with self.subTest(error=error):
                result, err_msg = cosine_compare(np.array(n_value), np.array(b_value))
                self.assertEqual(result, CompareConst.NAN)
                self.assertIn(error, err_msg)

    def test_cosine_preserves_noncontiguous_inputs(self):
        n_value = np.array([[3e200, 0.0], [4e200, 0.0]])[:, 0]
        b_value = np.array([[4e-200, 0.0], [3e-200, 0.0]])[:, 0]
        n_original, b_original = n_value.copy(), b_value.copy()
        result, err_msg = cosine_compare(n_value, b_value)
        self.assertAlmostEqual(result, 0.96, places=12)
        self.assertEqual(err_msg, "")
        np.testing.assert_array_equal(n_value, n_original)
        np.testing.assert_array_equal(b_value, b_original)

    def test_cosine_nonfinite_values_remain_uncomparable(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                result, err_msg = cosine_compare(np.array([value, 1.0]), np.array([1.0, 1.0]))
                self.assertEqual(result, CompareConst.NAN)
                self.assertIn("NaN", err_msg)

    def test_cosine_stable_through_algorithm_scheduler(self):
        results, err_msg = compare_ops_apply(
            np.array([1e308, 1e308]), np.array([1e308, 1e308]), False, "",
            column_names=[CompareConst.COSINE],
        )
        self.assertEqual(results, [1.0])
        self.assertEqual(err_msg, "")


class TestEuclideanDistanceAlgorithm(unittest.TestCase):
    def test_euclidean_normal(self):
        n_value = np.array([1.0, 2.0, 3.0])
        b_value = np.array([4.0, 5.0, 6.0])
        result, err_msg = euc_compare(n_value, b_value)
        expected = float(np.linalg.norm(np.array([1.0, 2.0, 3.0]) - np.array([4.0, 5.0, 6.0])))
        self.assertAlmostEqual(float(result), expected, places=5)
        self.assertEqual(err_msg, "")

    def test_euclidean_0d_tensor(self):
        n_value = np.array(1.0)
        b_value = np.array(1.0)
        result, err_msg = euc_compare(n_value, b_value)
        self.assertEqual(result, CompareConst.UNSUPPORTED)
        self.assertIn("0-d tensor", err_msg)

    def test_euclidean_length_1(self):
        n_value = np.array([1.0])
        b_value = np.array([1.0])
        result, err_msg = euc_compare(n_value, b_value)
        self.assertEqual(result, 0.0)
        self.assertIn(err_msg, "")

    def test_euclidean_identical(self):
        n_value = np.array([1.0, 2.0, 3.0])
        b_value = np.array([1.0, 2.0, 3.0])
        result, err_msg = euc_compare(n_value, b_value)
        self.assertEqual(result, 0.0)
        self.assertEqual(err_msg, "")


class TestMaxAbsErrAlgorithm(unittest.TestCase):
    def test_max_abs_err_normal(self):
        n_value = np.array([1.0, 2.0])
        b_value = np.array([0.0, 0.0])
        result, err_msg = max_abs_compare(n_value, b_value)
        self.assertEqual(result, 2.0)
        self.assertEqual(err_msg, "")

    def test_max_abs_err_identical(self):
        n_value = np.array([1.0, 2.0])
        b_value = np.array([1.0, 2.0])
        result, err_msg = max_abs_compare(n_value, b_value)
        self.assertEqual(result, 0.0)
        self.assertEqual(err_msg, "")

    def test_max_abs_err_0d_tensor(self):
        n_value = np.array(5.0)
        b_value = np.array(3.0)
        result, err_msg = max_abs_compare(n_value, b_value)
        self.assertEqual(result, 2.0)
        self.assertEqual(err_msg, "")


class TestMaxRelativeErrAlgorithm(unittest.TestCase):
    def test_max_relative_err_normal(self):
        n_value = np.array([1.0, 2.0])
        b_value = np.array([1.0, 1.0])
        result, err_msg = max_rel_compare(n_value, b_value)
        self.assertEqual(result, 1.0)
        self.assertEqual(err_msg, "")

    def test_max_relative_err_identical(self):
        n_value = np.array([1.0, 2.0])
        b_value = np.array([1.0, 2.0])
        result, err_msg = max_rel_compare(n_value, b_value)
        self.assertEqual(result, 0.0)
        self.assertEqual(err_msg, "")


class TestOneThousandErrAlgorithm(unittest.TestCase):
    def test_one_thousand_normal(self):
        n_value = np.array([1.0, 2.0])
        b_value = np.array([1.0, 1.0])
        result, err_msg = one_thousand_compare(n_value, b_value)
        self.assertEqual(result, 0.5)
        self.assertEqual(err_msg, "")

    def test_one_thousand_all_below_threshold(self):
        n_value = np.array([1.0, 1.0])
        b_value = np.array([1.0, 1.0])
        result, err_msg = one_thousand_compare(n_value, b_value)
        self.assertEqual(result, 1.0)
        self.assertEqual(err_msg, "")

    def test_one_thousand_0d_tensor(self):
        n_value = np.array(1.0)
        b_value = np.array(1.0)
        result, err_msg = one_thousand_compare(n_value, b_value)
        self.assertEqual(result, CompareConst.UNSUPPORTED)
        self.assertIn("0-d tensor", err_msg)


class TestFiveThousandErrAlgorithm(unittest.TestCase):
    def test_five_thousand_normal(self):
        n_value = np.array([1.0, 2.0])
        b_value = np.array([1.0, 1.0])
        result, err_msg = five_thousand_compare(n_value, b_value)
        self.assertEqual(result, 0.5)
        self.assertEqual(err_msg, "")

    def test_five_thousand_all_below_threshold(self):
        n_value = np.array([1.0, 1.0])
        b_value = np.array([1.0, 1.0])
        result, err_msg = five_thousand_compare(n_value, b_value)
        self.assertEqual(result, 1.0)
        self.assertEqual(err_msg, "")


if __name__ == "__main__":
    unittest.main()
