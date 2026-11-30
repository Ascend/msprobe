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

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import msprobe.core.config_check.verl_param_compare.verl_hyper_params_cmp as verl_cmp
from msprobe.core.common.const import CompareConst


class TestVerlHyperParamsCompare(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.npu_config = os.path.join(self.tmp_dir, "npu.json")
        self.bench_config = os.path.join(self.tmp_dir, "bench.json")
        self.output_dir = os.path.join(self.tmp_dir, "output")
        self.columns = CompareConst.VERL_HYPER_PARAM_COMPARE_COLUM

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)

    @staticmethod
    def _write_json(file_path, data):
        with open(file_path, "w", encoding="utf-8") as file_handle:
            json.dump(data, file_handle)

    def _read_result(self):
        csv_path = os.path.join(self.output_dir, "hyper_params_compare.csv")
        self.assertTrue(os.path.exists(csv_path))
        return pd.read_csv(
            csv_path,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )

    def test_compare_when_nested_configs_match_then_all_rows_are_consistent(self):
        config = {
            "learning_rate": 0.001,
            "actor": {
                "batch_size": 32,
                "optimizer": {
                    "name": "Adam",
                    "betas": [0.9, 0.999],
                },
            },
            "empty": {},
            "nullable": None,
        }
        self._write_json(self.npu_config, config)
        self._write_json(self.bench_config, config)

        verl_cmp.verl_compare_hyper_params(
            self.npu_config,
            self.bench_config,
            self.output_dir,
        )
        result = self._read_result()

        self.assertEqual(list(result.columns), self.columns)
        self.assertEqual(
            result[self.columns[0]].tolist(),
            [
                "actor/batch_size",
                "actor/optimizer/betas",
                "actor/optimizer/name",
                "empty",
                "learning_rate",
                "nullable",
            ],
        )
        self.assertTrue((result[self.columns[3]] == "是").all())

    def test_compare_when_values_change_or_are_missing_then_differences_are_reported(self):
        npu_config = {
            "learning_rate": 0.001,
            "batch_size": 32,
            "only_npu": True,
            "nullable": None,
            "actor": {"rollout": {"temperature": 0.8}},
        }
        bench_config = {
            "learning_rate": 0.002,
            "batch_size": 32,
            "only_bench": False,
            "nullable": None,
            "actor": {"rollout": {"temperature": 1.0}},
        }
        self._write_json(self.npu_config, npu_config)
        self._write_json(self.bench_config, bench_config)

        verl_cmp.verl_compare_hyper_params(
            self.npu_config,
            self.bench_config,
            self.output_dir,
        )
        result = self._read_result().set_index(self.columns[0])

        self.assertEqual(result.loc["learning_rate", self.columns[3]], "否")
        self.assertEqual(result.loc["batch_size", self.columns[3]], "是")
        self.assertEqual(result.loc["only_npu", self.columns[2]], "NA")
        self.assertEqual(result.loc["only_bench", self.columns[1]], "NA")
        self.assertEqual(result.loc["actor/rollout/temperature", self.columns[3]], "否")
        self.assertEqual(result.loc["nullable", self.columns[3]], "是")

    def test_compare_when_none_is_compared_with_missing_key_then_values_stay_distinct(self):
        self._write_json(self.npu_config, {"nullable": None})
        self._write_json(self.bench_config, {})

        verl_cmp.verl_compare_hyper_params(
            self.npu_config,
            self.bench_config,
            self.output_dir,
        )
        result = self._read_result().set_index(self.columns[0]).loc["nullable"]

        self.assertEqual(result[self.columns[1]], "None")
        self.assertEqual(result[self.columns[2]], "NA")
        self.assertEqual(result[self.columns[3]], "否")

    def test_compare_when_excluded_keywords_are_present_then_they_are_skipped(self):
        npu_config = {
            "learning_rate": 0.001,
            "profiler": {"step": 1},
            "ray_trainer": "npu",
            "actor_rollout_ref": {
                "ray_cluster": "npu-cluster",
            },
        }
        bench_config = {
            "learning_rate": 0.001,
            "profiler": {"step": 2},
            "ray_trainer": "bench",
            "actor_rollout_ref": {
                "ray_cluster": "bench-cluster",
            },
        }
        self._write_json(self.npu_config, npu_config)
        self._write_json(self.bench_config, bench_config)

        verl_cmp.verl_compare_hyper_params(
            self.npu_config,
            self.bench_config,
            self.output_dir,
        )
        result = self._read_result()

        self.assertEqual(result[self.columns[0]].tolist(), ["learning_rate"])
        self.assertEqual(result[self.columns[3]].tolist(), ["是"])

    def test_compare_when_input_path_is_invalid_then_check_error_is_propagated(self):
        with patch.object(
            verl_cmp,
            "check_file_or_directory_path",
            side_effect=RuntimeError("invalid input"),
        ) as mock_check:
            with self.assertRaisesRegex(RuntimeError, "invalid input"):
                verl_cmp.verl_compare_hyper_params(
                    self.npu_config,
                    self.bench_config,
                    self.output_dir,
                )

        mock_check.assert_called_once_with(self.npu_config)


if __name__ == "__main__":
    unittest.main()
