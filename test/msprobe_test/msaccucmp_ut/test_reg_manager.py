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

from cmp_utils.reg_manager import RegManager


class TestRegManager(unittest.TestCase):
    def test_match_pattern(self):
        self.assertTrue(RegManager.match_pattern(RegManager.NUMBER_PATTERN, "123"))
        self.assertFalse(RegManager.match_pattern(RegManager.NUMBER_PATTERN, "12a"))
        self.assertFalse(RegManager.match_pattern(RegManager.NUMBER_PATTERN, ""))

        self.assertTrue(RegManager.match_pattern(RegManager.SUPPORT_SHAPE_PATTERN, "1,2,3"))
        self.assertFalse(RegManager.match_pattern(RegManager.SUPPORT_SHAPE_PATTERN, "1,2,"))
        self.assertFalse(RegManager.match_pattern(RegManager.SUPPORT_SHAPE_PATTERN, "1"))

    def test_builtin_algorithm_index_pattern(self):
        self.assertTrue(RegManager.match_pattern(RegManager.BUILTIN_ALGORITHM_INDEX_PATTERN, "0"))
        self.assertTrue(RegManager.match_pattern(RegManager.BUILTIN_ALGORITHM_INDEX_PATTERN, "9"))
        self.assertFalse(RegManager.match_pattern(RegManager.BUILTIN_ALGORITHM_INDEX_PATTERN, "10"))

    def test_dump_file_patterns(self):
        self.assertTrue(RegManager.match_pattern(RegManager.STANDARD_DUMP_PATTERN, "ge.1.2.pb"))
        self.assertFalse(RegManager.match_pattern(RegManager.STANDARD_DUMP_PATTERN, "ge.1.pb"))
        self.assertTrue(RegManager.match_pattern(RegManager.QUANT_DUMP_PATTERN, "ge.1.2.quant"))
        self.assertTrue(RegManager.match_pattern(RegManager.NUMPY_DUMP_PATTERN, "ge.1.2.npy"))

    def test_format_convert_file_name_pattern(self):
        self.assertTrue(
            RegManager.match_pattern(RegManager.FORMAT_CONVERT_FILE_NAME_PATTERN, "convert_HWCN_to_NCHW.py")
        )
        self.assertTrue(
            RegManager.match_pattern(RegManager.FORMAT_CONVERT_FILE_NAME_PATTERN, "convert_HWCN_to_NCHW.pyc")
        )
        self.assertFalse(RegManager.match_pattern(RegManager.FORMAT_CONVERT_FILE_NAME_PATTERN, "HWCN_to_NCHW.py"))

    def test_support_path_pattern(self):
        self.assertTrue(RegManager.match_pattern(RegManager.SUPPORT_PATH_PATTERN, "/home/a_b-1.txt"))
        self.assertFalse(RegManager.match_pattern(RegManager.SUPPORT_PATH_PATTERN, "/home/a b.txt"))
        self.assertFalse(RegManager.match_pattern(RegManager.SUPPORT_PATH_PATTERN, "a\nb"))

    def test_match_group(self):
        matched, match = RegManager.match_group(
            RegManager.FORMAT_CONVERT_FILE_NAME_PATTERN, "convert_HWCN_to_NCHW.py"
        )
        self.assertTrue(matched)
        self.assertEqual(match.group(1), "convert_HWCN_to_NCHW")

        matched, match = RegManager.match_group(RegManager.NUMBER_PATTERN, "abc")
        self.assertFalse(matched)
        self.assertIsNone(match)

    def test_get_matchs(self):
        matches = RegManager.get_matchs(RegManager.FFTS_MANUAL_FIELD_PATTERN, "lxslice0-lxslice12")
        self.assertEqual([match.group() for match in matches], ["lxslice0", "lxslice12"])
