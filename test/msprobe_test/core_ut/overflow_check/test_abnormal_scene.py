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

from msprobe.core.overflow_check.abnormal_scene import (
    AnomalyScene,
    InputAnomalyOutputAnomalyScene,
    InputAnomalyOutputNormalScene,
    InputNormalOutputAnomalyScene,
    NumericalMutationScene,
)
from msprobe.core.overflow_check.api_info import APIInfo
from msprobe.core.overflow_check.level import OverflowLevel


def _make_api_info(input_args=None, input_kwargs=None, output_data=None):
    return APIInfo(
        api_name="torch.matmul.0.forward",
        input_args=input_args or [],
        input_kwargs=input_kwargs or {},
        output_data=output_data or [],
    )


class TestAnomalySceneBase(unittest.TestCase):
    def test_abstract_methods_not_implemented(self):
        scene = AnomalyScene(_make_api_info())
        with self.assertRaises(NotImplementedError):
            _ = scene.rank
        with self.assertRaises(NotImplementedError):
            scene.matches()

    def test_has_anomaly_supports_dict_list_and_other_types(self):
        self.assertTrue(AnomalyScene._has_anomaly({"Max": "inf"}))
        self.assertTrue(AnomalyScene._has_anomaly([{"Max": 1.0}, [{"Min": "NaN"}]]))
        self.assertFalse(AnomalyScene._has_anomaly({"Max": 1.0}))
        self.assertFalse(AnomalyScene._has_anomaly(1))
        self.assertFalse(AnomalyScene._has_anomaly(None))

    def test_get_details_collects_anomaly_positions(self):
        scene = InputAnomalyOutputNormalScene(
            _make_api_info(
                input_args=[{"Max": "inf"}, {"Max": 1.0}],
                input_kwargs={"a": {"Min": "-inf"}, "b": {"Min": 0}},
                output_data=[{"Mean": 0.0}],
            )
        )

        details = scene.get_details()

        self.assertEqual(details["api_name"], "torch.matmul.0.forward")
        self.assertEqual(details["rank"], OverflowLevel.MEDIUM.value)
        self.assertEqual(details["scene_type"], "InputAnomalyOutputNormalScene")
        self.assertEqual(details["input_args_anomaly_indices"], [0])
        self.assertEqual(details["input_kwargs_anomaly_keys"], ["a"])
        self.assertEqual(details["output_anomaly_indices"], [])


class TestInputOutputScenes(unittest.TestCase):
    def test_input_anomaly_output_normal(self):
        scene = InputAnomalyOutputNormalScene(
            _make_api_info(input_args=[{"Max": "inf"}], output_data=[{"Max": 1.0}])
        )
        self.assertTrue(scene.matches())
        self.assertEqual(scene.rank, OverflowLevel.MEDIUM)

    def test_input_anomaly_detected_in_kwargs(self):
        scene = InputAnomalyOutputNormalScene(
            _make_api_info(input_kwargs={"x": {"Min": "nan"}}, output_data=[{"Max": 1.0}])
        )
        self.assertTrue(scene.matches())

    def test_input_anomaly_output_anomaly(self):
        scene = InputAnomalyOutputAnomalyScene(
            _make_api_info(input_args=[{"Max": "inf"}], output_data=[{"Mean": "-inf"}])
        )
        self.assertTrue(scene.matches())
        self.assertEqual(scene.rank, OverflowLevel.HIGH)

    def test_input_normal_output_anomaly(self):
        scene = InputNormalOutputAnomalyScene(
            _make_api_info(input_args=[{"Max": 1.0}], output_data=[{"Max": "inf"}])
        )
        self.assertTrue(scene.matches())
        self.assertEqual(scene.rank, OverflowLevel.CRITICAL)


class TestNumericalMutationScene(unittest.TestCase):
    def test_scale_change_exceeds_threshold(self):
        scene = NumericalMutationScene(
            _make_api_info(
                input_args=[{"type": "torch.Tensor", "Norm": 1.0}],
                output_data=[{"type": "torch.Tensor", "Norm": 200.0}],
            ),
            threshold=100.0,
        )
        self.assertTrue(scene.matches())
        self.assertEqual(scene.rank, OverflowLevel.HIGH)

    def test_scale_change_collects_kwargs_norms(self):
        scene = NumericalMutationScene(
            _make_api_info(
                input_kwargs={"x": {"type": "torch.Tensor", "Norm": 2.0}},
                output_data=[{"type": "torch.Tensor", "Norm": 300.0}],
            ),
            threshold=100.0,
        )
        self.assertTrue(scene.matches())

    def test_scale_change_not_exceeds_threshold(self):
        scene = NumericalMutationScene(
            _make_api_info(
                input_args=[{"type": "torch.Tensor", "Norm": 1.0}],
                output_data=[{"type": "torch.Tensor", "Norm": 100.0}],
            ),
            threshold=100.0,
        )
        self.assertFalse(scene.matches())

    def test_non_tensor_and_missing_norm_are_ignored(self):
        scene = NumericalMutationScene(
            _make_api_info(
                input_args=[{"type": "torch.Tensor"}, {"type": "int", "Norm": 1.0}],
                output_data=[{"type": "torch.Tensor", "Norm": 200.0}],
            )
        )
        self.assertFalse(scene.matches())

    def test_nan_norm_is_ignored(self):
        scene = NumericalMutationScene(
            _make_api_info(
                input_args=[{"type": "torch.Tensor", "Norm": float("nan")}],
                output_data=[{"type": "torch.Tensor", "Norm": 200.0}],
            )
        )
        self.assertFalse(scene.matches())

    def test_zero_input_norm(self):
        scene = NumericalMutationScene(
            _make_api_info(
                input_args=[{"type": "torch.Tensor", "Norm": 0.0}],
                output_data=[{"type": "torch.Tensor", "Norm": 101.0}],
            ),
            threshold=100.0,
        )
        self.assertTrue(scene.matches())

    def test_get_details_contains_threshold_and_scale_change(self):
        scene = NumericalMutationScene(
            _make_api_info(
                input_args=[{"type": "torch.Tensor", "Norm": 1.0}],
                output_data=[{"type": "torch.Tensor", "Norm": 200.0}],
            ),
            threshold=100.0,
        )

        details = scene.get_details()

        self.assertEqual(details["threshold"], 100.0)
        self.assertTrue(details["scale_change_detected"])
        self.assertEqual(details["input_args_anomaly_indices"], [])
