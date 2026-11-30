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

import msprobe.core.parse.factory as parser_factory
from msprobe.core.common.exceptions import FileCheckException


class TestGetFirstFileInDirectory(unittest.TestCase):
    def test_get_first_file_when_directory_contains_nested_items_then_file_is_returned(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_dir = os.path.join(tmpdir, "nested")
            file_path = os.path.join(tmpdir, "dump.bin")
            os.mkdir(nested_dir)
            with open(file_path, "w", encoding="utf-8") as file_handle:
                file_handle.write("dump")

            result = parser_factory.get_first_file_in_directory(tmpdir)

        self.assertEqual(result, file_path)

    def test_get_first_file_when_directory_is_empty_then_none_is_returned(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertIsNone(parser_factory.get_first_file_in_directory(tmpdir))

    @patch("msprobe.core.parse.factory.os.listdir", side_effect=OSError("unreadable"))
    def test_get_first_file_when_os_error_occurs_then_none_is_returned(self, mock_listdir):
        self.assertIsNone(parser_factory.get_first_file_in_directory("/missing"))
        mock_listdir.assert_called_once_with("/missing")


class TestParserFactoryGetParser(unittest.TestCase):
    def setUp(self):
        self.factory = parser_factory.ParserFactory()

    def test_get_parser_when_file_has_bin_extension_then_tensor_parser_is_returned(self):
        tensor_parser = object()
        dump_path = "/tmp/DUMP.BIN"

        with patch.object(parser_factory.os.path, "isfile", return_value=True):
            with patch.object(parser_factory.os.path, "isdir", return_value=False):
                with patch.object(parser_factory, "check_file_or_directory_path") as mock_check:
                    with patch.object(
                        parser_factory,
                        "TensorBinFileParser",
                        return_value=tensor_parser,
                    ) as mock_tensor_parser:
                        result = self.factory.get_parser(dump_path)

        self.assertIs(result, tensor_parser)
        mock_check.assert_called_once_with(dump_path, isdir=False)
        mock_tensor_parser.assert_called_once_with()

    def test_get_parser_when_directory_starts_with_bin_file_then_tensor_parser_is_returned(self):
        tensor_parser = object()
        dump_path = "/tmp/dump_dir"
        first_file = "/tmp/dump_dir/rank_0.bin"

        with patch.object(parser_factory.os.path, "isfile", return_value=False):
            with patch.object(parser_factory.os.path, "isdir", return_value=True):
                with patch.object(parser_factory, "check_file_or_directory_path") as mock_check:
                    with patch.object(
                        parser_factory,
                        "get_first_file_in_directory",
                        return_value=first_file,
                    ) as mock_first_file:
                        with patch.object(
                            parser_factory,
                            "TensorBinFileParser",
                            return_value=tensor_parser,
                        ) as mock_tensor_parser:
                            result = self.factory.get_parser(dump_path)

        self.assertIs(result, tensor_parser)
        mock_check.assert_called_once_with(dump_path, isdir=True)
        mock_first_file.assert_called_once_with(dump_path)
        mock_tensor_parser.assert_called_once_with()

    @patch("msprobe.core.parse.factory.logger.error")
    def test_get_parser_when_directory_cannot_be_read_then_invalid_file_error_is_raised(self, mock_error):
        dump_path = "/tmp/empty_dir"

        with patch.object(parser_factory.os.path, "isfile", return_value=False):
            with patch.object(parser_factory.os.path, "isdir", return_value=True):
                with patch.object(parser_factory, "check_file_or_directory_path"):
                    with patch.object(
                        parser_factory,
                        "get_first_file_in_directory",
                        return_value=None,
                    ):
                        with self.assertRaises(FileCheckException) as context:
                            self.factory.get_parser(dump_path)

        self.assertEqual(context.exception.code, FileCheckException.INVALID_FILE_ERROR)
        self.assertIn(dump_path, context.exception.error_info)
        mock_error.assert_called_once()
        self.assertIn(dump_path, mock_error.call_args.args[0])

    @patch("msprobe.core.parse.factory.logger.error")
    def test_get_parser_when_path_is_invalid_then_invalid_file_error_is_raised(self, mock_error):
        dump_path = "/tmp/not_found"

        with patch.object(parser_factory.os.path, "isfile", return_value=False):
            with patch.object(parser_factory.os.path, "isdir", return_value=False):
                with self.assertRaises(FileCheckException) as context:
                    self.factory.get_parser(dump_path)

        self.assertEqual(context.exception.code, FileCheckException.INVALID_FILE_ERROR)
        self.assertIn(dump_path, context.exception.error_info)
        mock_error.assert_called_once()
        self.assertIn(dump_path, mock_error.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
