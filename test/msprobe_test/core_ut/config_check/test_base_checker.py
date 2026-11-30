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

import os
import tempfile
import unittest
from unittest.mock import patch

from msprobe.core.common.file_utils import FileCheckException
from msprobe.core.config_check.checkers.base_checker import BaseChecker, PackInput


class _Checker(BaseChecker):
    input_needed = True
    target_name_in_zip = "target.txt"

    @staticmethod
    def compare(bench_dir, cmp_dir, output_path):
        return bench_dir, cmp_dir, output_path


class TestPackInput(unittest.TestCase):
    def test_valid_input_without_model(self):
        pack_input = PackInput("output.zip", None, "run.sh")
        self.assertIsNone(pack_input.model)
        self.assertEqual(pack_input.output_zip_path, "output.zip")
        self.assertEqual(pack_input.shell_path, "run.sh")

    def test_model_list_uses_first_element(self):
        model = object()
        with patch(
            "msprobe.core.config_check.checkers.base_checker.FmkAdp.is_nn_module", return_value=True
        ) as mock_is_nn_module:
            pack_input = PackInput("output.zip", [model], "run.sh")

        self.assertIs(pack_input.model, model)
        mock_is_nn_module.assert_called_once_with(model)

    def test_empty_model_list_is_ignored(self):
        pack_input = PackInput("output.zip", [], "run.sh")
        self.assertEqual(pack_input.model, [])

    def test_invalid_model_then_raise(self):
        with patch(
            "msprobe.core.config_check.checkers.base_checker.FmkAdp.is_nn_module", return_value=False
        ):
            with self.assertRaises(Exception) as ctx:
                PackInput("output.zip", object(), "run.sh")
        self.assertIn("model is not", str(ctx.exception))

    def test_output_zip_path_must_be_string_with_zip_suffix(self):
        with self.assertRaises(Exception):
            PackInput(123, None, "run.sh")
        with self.assertRaises(Exception):
            PackInput("output.rar", None, "run.sh")

    def test_output_zip_path_with_special_character_then_raise(self):
        with self.assertRaises(FileCheckException):
            PackInput("output*.zip", None, "run.sh")


class TestBaseChecker(unittest.TestCase):
    def test_default_methods_return_none(self):
        self.assertIsNone(BaseChecker.pack(None))
        self.assertIsNone(BaseChecker.compare(None, None, None))
        self.assertIsNone(BaseChecker.apply_patches(None))

    def test_compare_ex_returns_none_when_target_missing(self):
        with tempfile.TemporaryDirectory() as bench_dir, tempfile.TemporaryDirectory() as cmp_dir:
            result = _Checker.compare_ex(bench_dir, cmp_dir, "output")

        self.assertEqual(result, (None, None, None))

    def test_compare_ex_delegates_when_target_exists(self):
        with tempfile.TemporaryDirectory() as bench_dir, tempfile.TemporaryDirectory() as cmp_dir:
            for directory in (bench_dir, cmp_dir):
                with open(os.path.join(directory, _Checker.target_name_in_zip), "w", encoding="utf-8") as file:
                    file.write("data")

            result = _Checker.compare_ex(bench_dir, cmp_dir, "output")

        self.assertEqual(result, (bench_dir, cmp_dir, "output"))
