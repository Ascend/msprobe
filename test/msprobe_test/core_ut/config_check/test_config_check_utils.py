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

import msprobe.core.config_check.utils.utils as config_utils
from msprobe.core.common.const import Const


class TestMergeKeys(unittest.TestCase):
    def test_merge_keys_when_dictionaries_overlap_then_union_is_returned(self):
        result = config_utils.merge_keys({"a": 1, "b": 2}, {"b": 3, "c": 4})

        self.assertEqual(result, {"a", "b", "c"})


class TestCompareDict(unittest.TestCase):
    def test_compare_dict_when_values_change_then_change_is_reported(self):
        result = config_utils.compare_dict(
            {"learning_rate": 0.1, "batch_size": 32},
            {"learning_rate": 0.2, "batch_size": 32},
        )

        self.assertEqual(result, ["learning_rate: 0.1 -> 0.2"])

    def test_compare_dict_when_keys_are_added_or_deleted_then_both_are_reported(self):
        result = config_utils.compare_dict({"old": 1, "same": 2}, {"same": 2, "new": 3})

        self.assertCountEqual(
            result,
            [
                "old: [deleted] -> 1",
                "new: [added] -> 3",
            ],
        )


class TestConfigCheckingPrint(unittest.TestCase):
    def test_config_checking_print_when_called_then_logger_receives_prefixed_message(self):
        with patch.object(config_utils.logger, "info") as mock_info:
            config_utils.config_checking_print("batch size differs")

        mock_info.assert_called_once_with("[config checking log] batch size differs")


class TestGetTensorFeatures(unittest.TestCase):
    def test_get_tensor_features_when_called_then_all_framework_metrics_are_collected(self):
        tensor = object()
        with patch.object(config_utils.FmkAdp, "tensor_max", return_value=4.0) as mock_max:
            with patch.object(config_utils.FmkAdp, "tensor_min", return_value=1.0) as mock_min:
                with patch.object(config_utils.FmkAdp, "tensor_mean", return_value=2.5) as mock_mean:
                    with patch.object(config_utils.FmkAdp, "tensor_norm", return_value=3.5) as mock_norm:
                        result = config_utils.get_tensor_features(tensor)

        self.assertEqual(
            result,
            {
                "max": 4.0,
                "min": 1.0,
                "mean": 2.5,
                "norm": 3.5,
            },
        )
        mock_max.assert_called_once_with(tensor)
        mock_min.assert_called_once_with(tensor)
        mock_mean.assert_called_once_with(tensor)
        mock_norm.assert_called_once_with(tensor)


class TestCompareDicts(unittest.TestCase):
    def test_compare_dicts_when_nested_values_change_then_paths_are_returned(self):
        benchmark = {
            "learning_rate": 0.1,
            "optimizer": {
                "name": "Adam",
                "betas": [0.9, 0.999],
                "removed": True,
            },
            "removed": "old",
        }
        compare = {
            "learning_rate": 0.2,
            "optimizer": {
                "name": "Adam",
                "betas": [0.9, 0.99],
                "added": True,
            },
            "added": "new",
        }

        deleted, added, changed, result = config_utils.compare_dicts(
            benchmark,
            compare,
            path="root/",
        )

        self.assertCountEqual(
            deleted,
            [
                "[Deleted]: root/optimizer/removed",
                "[Deleted]: root/removed",
            ],
        )
        self.assertCountEqual(
            added,
            [
                "[Added]: root/optimizer/added",
                "[Added]: root/added",
            ],
        )
        self.assertCountEqual(
            changed,
            [
                "[Changed]: root/learning_rate : 0.1 -> 0.2",
                "[Changed]: root/optimizer/betas : [0.9, 0.999] -> [0.9, 0.99]",
            ],
        )
        self.assertEqual(
            result,
            {
                "learning_rate": "[changed]: 0.1 -> 0.2",
                "optimizer": {
                    "removed": "[deleted]",
                    "added": "[added]",
                    "betas": "[changed]: [0.9, 0.999] -> [0.9, 0.99]",
                },
                "removed": "[deleted]",
                "added": "[added]",
            },
        )


class TestUpdateDict(unittest.TestCase):
    def test_update_dict_when_new_key_is_present_then_value_is_added(self):
        original = {"batch_size": 32}

        config_utils.update_dict(original, {"learning_rate": 0.1})

        self.assertEqual(
            original,
            {
                "batch_size": 32,
                "learning_rate": 0.1,
            },
        )

    def test_update_dict_when_same_key_has_new_value_then_duplicate_is_recorded(self):
        original = {"learning_rate": 0.1}

        config_utils.update_dict(original, {"learning_rate": 0.2})

        self.assertEqual(
            original,
            {
                "learning_rate": {
                    "description": "duplicate_value",
                    "values": [0.1, 0.2],
                },
            },
        )

class TestProcessPassCheck(unittest.TestCase):
    def test_process_pass_check_when_error_exists_then_error_has_priority(self):
        data = {
            Const.CONFIG_CHECK_ERROR: ["invalid batch size"],
            Const.CONFIG_CHECK_WARNING: ["deprecated field"],
        }

        self.assertEqual(
            config_utils.process_pass_check(data),
            Const.CONFIG_CHECK_ERROR,
        )

    def test_process_pass_check_when_only_warning_exists_then_warning_is_returned(self):
        data = {Const.CONFIG_CHECK_WARNING: ["deprecated field"]}

        self.assertEqual(
            config_utils.process_pass_check(data),
            Const.CONFIG_CHECK_WARNING,
        )

    def test_process_pass_check_when_no_issue_exists_then_pass_is_returned(self):
        self.assertEqual(
            config_utils.process_pass_check({}),
            Const.CONFIG_CHECK_PASS,
        )


if __name__ == "__main__":
    unittest.main()
