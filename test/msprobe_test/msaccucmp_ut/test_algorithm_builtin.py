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

from algorithm_manager.algorithm_parameter import AlgorithmParameter
from algorithm_manager.builtin_algorithm import alg_AccumulatedRelativeError
from algorithm_manager.builtin_algorithm import alg_CosineSimilarity
from algorithm_manager.builtin_algorithm import alg_KullbackLeiblerDivergence
from algorithm_manager.builtin_algorithm import alg_MaxAbsoluteError
from algorithm_manager.builtin_algorithm import alg_MaxRelativeError
from algorithm_manager.builtin_algorithm import alg_MeanAbsoluteError
from algorithm_manager.builtin_algorithm import alg_MeanRelativeError
from algorithm_manager.builtin_algorithm import alg_RelativeEuclideanDistance
from algorithm_manager.builtin_algorithm import alg_RootMeanSquareError
from algorithm_manager.builtin_algorithm import alg_StandardDeviation
from cmp_utils.utils_type import ShapeType


class TestSimpleAlgorithms(unittest.TestCase):
    def test_max_absolute_error(self):
        result, message = alg_MaxAbsoluteError.compare(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 5.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "2.000000")
        self.assertEqual(message, "")

    def test_mean_absolute_error(self):
        result, message = alg_MeanAbsoluteError.compare(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 5.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "1.666667")
        self.assertEqual(message, "")

    def test_root_mean_square_error(self):
        result, message = alg_RootMeanSquareError.compare(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 5.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "1.732051")
        self.assertEqual(message, "")

    def test_accumulated_relative_error(self):
        result, message = alg_AccumulatedRelativeError.compare(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 5.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "1.400000")
        self.assertEqual(message, "")

    def test_max_relative_error(self):
        result, message = alg_MaxRelativeError.compare(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 5.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "0.500000")
        self.assertEqual(message, "")

    def test_mean_relative_error(self):
        result, message = alg_MeanRelativeError.compare(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 5.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "0.466667")
        self.assertEqual(message, "")

    def test_relative_algorithms_ignore_zero_ground_truth(self):
        my_output = np.array([1.0, 1.0])
        ground_truth = np.array([0.0, 2.0])

        with np.errstate(divide="ignore", invalid="ignore"):
            accumulated, _ = alg_AccumulatedRelativeError.compare(my_output, ground_truth, AlgorithmParameter())
            max_relative, _ = alg_MaxRelativeError.compare(my_output, ground_truth, AlgorithmParameter())
            mean_relative, _ = alg_MeanRelativeError.compare(my_output, ground_truth, AlgorithmParameter())

        self.assertEqual(accumulated, "0.500000")
        self.assertEqual(max_relative, "0.500000")
        self.assertEqual(mean_relative, "0.250000")

    def test_relative_euclidean_distance(self):
        result, message = alg_RelativeEuclideanDistance.compare(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 5.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "0.447214")
        self.assertEqual(message, "")

    def test_relative_euclidean_distance_with_zero_ground_truth(self):
        result, message = alg_RelativeEuclideanDistance.compare(
            np.array([1.0, 2.0]), np.array([0.0, 0.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "0.000000")
        self.assertEqual(message, "")

    def test_standard_deviation(self):
        result, message = alg_StandardDeviation.compare(
            np.array([1.0, 2.0, 3.0]), np.array([3.0, 4.0, 5.0]), AlgorithmParameter()
        )
        self.assertEqual(result, "(2.000;0.816),(4.000;0.816)")
        self.assertEqual(message, "")

    def test_standard_deviation_small_values_are_reset_to_zero(self):
        result, message = alg_StandardDeviation.compare(
            np.array([0.0001, 0.0002]), np.array([0.0001, 0.0002]), AlgorithmParameter()
        )
        self.assertEqual(result, "(0.000;0.000),(0.000;0.000)")
        self.assertEqual(message, "")


class TestCosineSimilarity(unittest.TestCase):
    @staticmethod
    def _make_args():
        args = AlgorithmParameter()
        args.shape_type = ShapeType.Tensor
        args.my_output_dump_file = "my_output.bin"
        args.ground_truth_dump_file = "ground_truth.bin"
        return args

    def test_scalar_tensor(self):
        args = self._make_args()
        args.shape_type = ShapeType.Scalar
        result, message = alg_CosineSimilarity.compare(1.0, 2.0, args)
        self.assertEqual(result, "1.000000")
        self.assertEqual(message, "This tensor is scalar.")

    def test_same_direction(self):
        result, message = alg_CosineSimilarity.compare(
            np.array([1.0, 0.0]), np.array([2.0, 0.0]), self._make_args()
        )
        self.assertEqual(result, "1.000000")
        self.assertEqual(message, "")

    def test_orthogonal_vectors(self):
        result, message = alg_CosineSimilarity.compare(
            np.array([1.0, 0.0]), np.array([0.0, 1.0]), self._make_args()
        )
        self.assertEqual(result, "0.000000")
        self.assertEqual(message, "")

    def test_both_all_zero(self):
        result, message = alg_CosineSimilarity.compare(
            np.array([0.0, 0.0]), np.array([0.0, 0.0]), self._make_args()
        )
        self.assertEqual(result, "1.0")
        self.assertEqual(message, "")

    def test_my_output_all_zero_returns_nan(self):
        result, message = alg_CosineSimilarity.compare(
            np.array([0.0, 0.0]), np.array([1.0, 0.0]), self._make_args()
        )
        self.assertEqual(result, "NaN")
        self.assertIn("my_output.bin", message)

    def test_ground_truth_all_zero_returns_nan(self):
        result, message = alg_CosineSimilarity.compare(
            np.array([1.0, 0.0]), np.array([0.0, 0.0]), self._make_args()
        )
        self.assertEqual(result, "NaN")
        self.assertIn("ground_truth.bin", message)


class TestKullbackLeiblerDivergence(unittest.TestCase):
    @staticmethod
    def _make_args():
        args = AlgorithmParameter()
        args.my_output_dump_file = "my_output.bin"
        args.ground_truth_dump_file = "ground_truth.bin"
        return args

    def test_identical_data_returns_zero(self):
        result, message = alg_KullbackLeiblerDivergence.compare(
            np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), self._make_args()
        )
        self.assertEqual(result, "0.000000")
        self.assertEqual(message, "")

    def test_different_data_returns_positive_value(self):
        result, message = alg_KullbackLeiblerDivergence.compare(
            np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 3.0]), self._make_args()
        )
        self.assertGreater(float(result), 0.0)
        self.assertEqual(message, "")


class TestAlgorithmParameter(unittest.TestCase):
    def test_get_returns_attribute_dict(self):
        args = AlgorithmParameter()
        self.assertEqual(args.get(), {})
        args.threshold = 0.1
        self.assertEqual(args.get_dict(), {"threshold": 0.1})
