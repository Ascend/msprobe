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

from msprobe.core.common.const import FileCheckConst
from msprobe.core.config_check.utils.hyperparameter_parser import (
    Parser,
    ParserFactory,
    ShellParser,
    YamlParser,
)


class _FailingParser(Parser):
    def parse(self, file_path: str) -> dict:
        raise ValueError("parse failed")


class TestParserBase(unittest.TestCase):
    def test_run_returns_parse_result(self):
        class _StaticParser(Parser):
            def parse(self, file_path: str) -> dict:
                return {"key": file_path}

        self.assertEqual(_StaticParser().run("path"), {"key": "path"})

    def test_run_skips_when_parse_fails(self):
        self.assertEqual(_FailingParser().run("path"), {})

    def test_abstract_parse_default_body(self):
        self.assertIsNone(Parser.parse(object(), "path"))


class TestShellParser(unittest.TestCase):
    def _write_script(self, content):
        file = tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False, encoding="utf-8")
        file.write(content)
        file.close()
        self.addCleanup(os.remove, file.name)
        return file.name

    def test_parse_msrun_with_args_block_and_env_var(self):
        script_path = self._write_script(
            "#!/bin/bash\n"
            "# comment --ignored 1\n"
            "export WORKER_NUM=8\n"
            'TRAIN_ARGS="--epochs 10\n'
            '--lr 0.01"\n'
            "msrun --worker_num $WORKER_NUM --join True python train.py $TRAIN_ARGS --flag\n"
        )

        result = ShellParser().parse(script_path)

        self.assertEqual(result["worker_num"], "8")
        self.assertEqual(result["join"], "True")
        self.assertEqual(result["epochs"], "10")
        self.assertEqual(result["lr"], "0.01")
        self.assertIs(result["flag"], True)

    def test_parse_torchrun_command(self):
        script_path = self._write_script(
            "torchrun --nproc_per_node 8 --script train.py --save_path /tmp/out\n"
        )

        result = ShellParser().parse(script_path)

        self.assertEqual(result["nproc_per_node"], "8")
        self.assertEqual(result["script"], "train.py")
        self.assertEqual(result["save_path"], "/tmp/out")

    def test_parse_torch_distributed_launch_command(self):
        script_path = self._write_script(
            "python3 -m torch.distributed.launch --nproc 4 --epoch 3 train.py\n"
        )

        result = ShellParser().parse(script_path)

        self.assertEqual(result["nproc"], "4")
        self.assertEqual(result["epoch"], "3")

    def test_parse_without_launch_command_returns_empty_dict(self):
        script_path = self._write_script("echo hello\n")

        self.assertEqual(ShellParser().parse(script_path), {})

    def test_run_returns_empty_dict_when_file_missing(self):
        self.assertEqual(ShellParser().run("/nonexistent/run.sh"), {})


class TestYamlParser(unittest.TestCase):
    def setUp(self):
        self.parser = YamlParser()
        self.parser.hyperparameters = {}

    def _write_yaml(self, content):
        file = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
        file.write(content)
        file.close()
        self.addCleanup(os.remove, file.name)
        return file.name

    def test_parse_nested_parameters(self):
        yaml_path = self._write_yaml(
            "top: 1\n"
            "nested:\n"
            "  name: value\n"
            "  items:\n"
            "    - 1\n"
            "    - 2\n"
            "  enabled: true\n"
        )

        result = self.parser.parse(yaml_path)

        self.assertEqual(result["top"], 1)
        self.assertEqual(result["nested.name"], "value")
        self.assertEqual(result["nested.items"], [1, 2])
        self.assertIs(result["nested.enabled"], True)

    def test_parse_list_of_dicts_uses_index_prefix(self):
        yaml_path = self._write_yaml(
            "complex_list:\n"
            "  - key: value\n"
            "    number: 2\n"
            "  - plain\n"
        )

        result = self.parser.parse(yaml_path)

        self.assertEqual(result["complex_list.0.key"], "value")
        self.assertEqual(result["complex_list.0.number"], 2)
        self.assertEqual(result["complex_list.1"], "plain")

    def test_run_returns_empty_dict_when_file_missing(self):
        self.assertEqual(self.parser.run("/nonexistent/config.yaml"), {})


class TestParserFactory(unittest.TestCase):
    def setUp(self):
        self.factory = ParserFactory()

    def test_get_shell_parser(self):
        self.assertIsInstance(self.factory.get_parser(FileCheckConst.SHELL_SUFFIX), ShellParser)

    def test_get_yaml_parser(self):
        self.assertIsInstance(self.factory.get_parser(FileCheckConst.YAML_SUFFIX), YamlParser)

    def test_get_invalid_parser_then_raise(self):
        with self.assertRaises(ValueError):
            self.factory.get_parser(".txt")
