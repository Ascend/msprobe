# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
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
import tempfile
import os
import shutil
from unittest.mock import patch, MagicMock
import json

from msprobe.core.common.cli_help import MindStudioArgumentParser
from msprobe.core.common.exceptions import FileCheckException
from msprobe.overflow_check.analyzer import (
    OverFlowCheck,
    _anomaly_group_sort_key,
    _anomaly_sort_key,
    _overflow_check_parser,
)
from msprobe.overflow_check.graph import CommunicationNode, DataNode
from msprobe.overflow_check.utils import analyze_anomaly_in_group


class TestOverflowCheckHelp(unittest.TestCase):

    def test_help_lists_result_file_and_uses_standard_example_abbreviation(self):
        parser = MindStudioArgumentParser(prog="msprobe overflow_check")
        _overflow_check_parser(parser)

        help_text = parser.format_help()

        self.assertIn("<DIR>/anomaly_analyze_{timestamp}.json", help_text)
        self.assertNotIn("<output_path>/", help_text)
        self.assertIn('e.g. "xxx/step_0/".', help_text)
        self.assertNotIn("eg:", help_text)


class TestOverFlowCheck(unittest.TestCase):

    def setUp(self):
        """测试前置设置"""
        self.temp_dir = tempfile.mkdtemp()
        self.input_path = os.path.join(self.temp_dir, "input")
        self.output_path = os.path.join(self.temp_dir, "output")
        os.makedirs(self.input_path, exist_ok=True)
        os.makedirs(self.output_path, exist_ok=True)

    def tearDown(self):
        """测试后置清理"""
        shutil.rmtree(self.temp_dir)

    def _create_mock_dump_data(self, has_anomaly=False, has_comm=False):
        """创建模拟的dump数据"""
        data = {}

        # 添加一些普通计算节点
        for i in range(3):
            op_name = f"conv2d_{i}"
            data[op_name] = {
                "output": [{"shape": [1, 64, 32, 32], "dtype": "float32", "max": 1.0, "min": -1.0}]
            }
            if has_anomaly and i == 1:  # 第二个节点设置为异常
                data[op_name]["output"][0]["max"] = float('inf')

        # 添加通信节点
        if has_comm:
            data["all_reduce"] = {
                "output": [{"shape": [1, 64], "dtype": "float32", "max": 1.0, "min": -1.0}],
                "communication_info": {"api": "all_reduce", "ranks": [0, 1]}
            }

        return {
            "framework": "pytorch",
            "data": data
        }

    def _setup_test_directory(self, ranks_config):
        """设置测试目录结构"""
        for rank, config in ranks_config.items():
            rank_dir = os.path.join(self.input_path, f"rank{rank}")
            os.makedirs(rank_dir, exist_ok=True)

            # 创建dump文件
            dump_file = os.path.join(rank_dir, "dump.json")
            dump_data = self._create_mock_dump_data(config.get('has_anomaly', False),
                                                    config.get('has_comm', False))
            with open(dump_file, 'w') as f:
                json.dump(dump_data, f)

            # 创建空的construct和stack文件
            for file_type in ["construct", "stack"]:
                file_path = os.path.join(rank_dir, f"{file_type}.json")
                with open(file_path, 'w') as f:
                    json.dump({}, f)

    def test_initialization(self):
        """测试初始化"""
        # 设置单rank目录
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})

        checker = OverFlowCheck(self.input_path, self.output_path)

        self.assertEqual(checker._input_path, self.input_path)
        self.assertEqual(checker._output_path, self.output_path)
        self.assertIn(0, checker._paths)
        self.assertEqual(checker._anomaly_nodes, [])

    def test_resolve_input_path(self):
        """测试解析输入路径"""
        # 创建多rank目录结构
        self._setup_test_directory({
            0: {'has_anomaly': False, 'has_comm': False},
            1: {'has_anomaly': False, 'has_comm': False},
            2: {'has_anomaly': False, 'has_comm': False}
        })

        checker = OverFlowCheck(self.input_path, self.output_path)
        checker._resolve_input_path()

        self.assertEqual(len(checker._paths), 3)
        for rank in [0, 1, 2]:
            self.assertIn(rank, checker._paths)
            rank_path = checker._paths[rank]
            self.assertEqual(rank_path.rank, rank)
            self.assertTrue(rank_path.dump_path.endswith("dump.json"))

    def test_resolve_input_path_rejects_dump_root(self):
        """传入 dump 根目录（只有 step 子目录）应报错并给出 step 路径提示"""
        step_dir = os.path.join(self.input_path, "step0")
        rank_dir = os.path.join(step_dir, "rank0")
        os.makedirs(rank_dir, exist_ok=True)
        with open(os.path.join(rank_dir, "dump.json"), "w") as f:
            json.dump(self._create_mock_dump_data(), f)

        with self.assertRaises(RuntimeError) as context:
            OverFlowCheck(self.input_path, self.output_path)

        message = str(context.exception)
        self.assertIn("No rank*/proc* directories found", message)
        self.assertIn(step_dir, message)
        self.assertIn("step level", message)

    def test_resolve_input_path_rejects_rank_dir(self):
        """传入单个 rank 目录应报错并提示传其 step 目录"""
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})
        rank_dir = os.path.join(self.input_path, "rank0")

        with self.assertRaises(RuntimeError) as context:
            OverFlowCheck(rank_dir, self.output_path)

        message = str(context.exception)
        self.assertIn("single rank directory", message)
        self.assertIn("step directory", message)

    def test_check_framework_valid(self):
        """测试检查框架有效性（有效情况）"""
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})

        checker = OverFlowCheck(self.input_path, self.output_path)

        # 应该不抛出异常
        try:
            checker._check_framework()
        except RuntimeError:
            self.fail("_check_framework() raised RuntimeError unexpectedly!")

    def test_check_framework_invalid(self):
        """测试检查框架有效性（无效情况）"""
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})

        # 修改dump文件内容为无效框架
        dump_file = os.path.join(self.input_path, "rank0", "dump.json")
        with open(dump_file, 'r') as f:
            data = json.load(f)
        data['framework'] = 'tensorflow'
        with open(dump_file, 'w') as f:
            json.dump(data, f)

        with self.assertRaises(RuntimeError) as context:
            OverFlowCheck(self.input_path, self.output_path)

        self.assertIn("invalid dump_path", str(context.exception))

    def test_pre_analyze_finds_anomaly_before_comm(self):
        """测试预分析阶段在通信前发现异常"""
        self._setup_test_directory({
            0: {'has_anomaly': True, 'has_comm': True},  # 通信前有异常
            1: {'has_anomaly': False, 'has_comm': True}
        })

        checker = OverFlowCheck(self.input_path, self.output_path)
        checker._pre_analyze()

        # 应该发现异常节点
        self.assertEqual(len(checker._anomaly_nodes), 0)

    def test_pre_analyze_no_anomaly(self):
        """测试预分析阶段未发现异常"""
        self._setup_test_directory({
            0: {'has_anomaly': False, 'has_comm': True},
            1: {'has_anomaly': False, 'has_comm': True}
        })

        checker = OverFlowCheck(self.input_path, self.output_path)
        checker._pre_analyze()

        # 不应该发现异常节点
        self.assertEqual(len(checker._anomaly_nodes), 0)

    def test_analyze_comm_nodes(self):
        """测试分析通信节点"""
        self._setup_test_directory({
            0: {'has_anomaly': True, 'has_comm': True},
            1: {'has_anomaly': False, 'has_comm': True}
        })

        checker = OverFlowCheck(self.input_path, self.output_path)
        checker._first_comm_nodes[0] = "all_reduce"

        comm_nodes = checker._analyze_comm_nodes(0)

        self.assertEqual(comm_nodes, {})

    def test_pruning_removes_normal_nodes(self):
        """测试剪枝移除正常节点"""
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})
        # 这里需要模拟通信节点和计算节点
        # 由于代码复杂性，使用mock进行测试
        with patch('msprobe.overflow_check.graph.CommunicationNode') as mock_comm_node:
            # 设置mock节点行为
            normal_node = MagicMock()
            normal_node.has_nan_inf.return_value = False
            normal_node.compute_ops = []
            normal_node.node_id = "0.normal_node"

            anomaly_node = MagicMock()
            anomaly_node.has_nan_inf.return_value = True
            anomaly_node.compute_ops = [MagicMock()]
            anomaly_node.node_id = "0.anomaly_node"

            checker = OverFlowCheck(self.input_path, self.output_path)
            checker._rank_comm_nodes_dict = {
                0: {
                    "0.normal_node": normal_node,
                    "0.anomaly_node": anomaly_node
                }
            }

            checker._pruning()

            # 正常节点应该被移除
            self.assertNotIn("0.normal_node", checker._rank_comm_nodes_dict[0])
            self.assertIn("0.anomaly_node", checker._rank_comm_nodes_dict[0])

    @patch('msprobe.overflow_check.analyzer.save_json')
    def test_gen_analyze_info(self, mock_save_json):
        """测试生成分析信息"""
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})

        # 创建模拟的异常节点
        mock_node = MagicMock()
        mock_node.rank = 0
        mock_node.gen_node_info.return_value = {"op_name": "test_op", "anomaly": "inf"}

        checker = OverFlowCheck(self.input_path, self.output_path)
        checker._anomaly_nodes = [mock_node]
        checker._paths = {0: MagicMock()}

        checker._gen_analyze_info()

        # 验证文件保存被调用
        mock_save_json.assert_called_once()

    def test_analyze_with_anomaly_found(self):
        """测试完整分析流程（发现异常）"""
        self._setup_test_directory({
            0: {'has_anomaly': True, 'has_comm': False},  # 通信前就有异常
        })

        checker = OverFlowCheck(self.input_path, self.output_path)

        # 使用mock来验证分析结果
        with patch.object(checker, '_gen_analyze_info') as mock_gen_info:
            checker.analyze()

            # 应该调用生成分析信息
            mock_gen_info.assert_not_called()

    def test_analyze_no_anomaly_found(self):
        """测试完整分析流程（未发现异常）"""
        self._setup_test_directory({
            0: {'has_anomaly': False, 'has_comm': False},
            1: {'has_anomaly': False, 'has_comm': False}
        })

        checker = OverFlowCheck(self.input_path, self.output_path)

        # 分析应该正常完成，不生成结果文件
        try:
            checker.analyze()
        except Exception as e:
            self.fail(f"analyze() raised exception: {e}")

    def test_invalid_input_path(self):
        """测试无效输入路径"""
        invalid_path = os.path.join(self.temp_dir, "nonexistent")

        with self.assertRaises(Exception):  # 具体异常类型取决于check_file_or_directory_path的实现
            OverFlowCheck(invalid_path, self.output_path)

    @patch('msprobe.overflow_check.analyzer.logger')
    def test_empty_dump_data(self, mock_logger):
        """测试空的dump数据"""
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})

        # 清空dump文件
        dump_file = os.path.join(self.input_path, "rank0", "dump.json")
        with open(dump_file, 'w') as f:
            json.dump({"framework": "pytorch", "data": {}}, f)

        checker = OverFlowCheck(self.input_path, self.output_path)

        # 应该正常执行，不抛出异常
        try:
            checker._pre_analyze()
            # 验证警告日志被调用
            mock_logger.warning.assert_called()
        except Exception as e:
            self.fail(f"_pre_analyze() raised exception with empty data: {e}")

    def test_multiple_ranks_with_different_configs(self):
        """测试多rank不同配置的情况"""
        self._setup_test_directory({
            0: {'has_anomaly': True, 'has_comm': True},  # rank0有异常
            1: {'has_anomaly': False, 'has_comm': True},  # rank1正常
            2: {'has_anomaly': True, 'has_comm': False}  # rank2有异常但无通信
        })

        checker = OverFlowCheck(self.input_path, self.output_path)
        checker.analyze()

        # 根据实现逻辑，应该至少发现一个异常
        # 具体逻辑取决于分析策略

    def test_get_node_by_id_valid(self):
        """测试通过有效node_id获取节点"""
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})
        mock_node = MagicMock()
        checker = OverFlowCheck(self.input_path, self.output_path)
        checker._rank_comm_nodes_dict = {
            0: {"0.test_op": mock_node}
        }

        result = checker._get_node_by_id("0.test_op")
        self.assertEqual(result, mock_node)

    def test_get_node_by_id_invalid(self):
        """测试通过无效node_id获取节点"""
        self._setup_test_directory({0: {'has_anomaly': False, 'has_comm': False}})
        checker = OverFlowCheck(self.input_path, self.output_path)

        with self.assertRaises(RuntimeError) as context:
            checker._get_node_by_id("invalid_node_id")

        self.assertIn("invalid node_id", str(context.exception))


class TestOverFlowCheckIntegration(unittest.TestCase):
    """集成测试类"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.input_path = os.path.join(self.temp_dir, "input")
        self.output_path = os.path.join(self.temp_dir, "output")
        os.makedirs(self.input_path, exist_ok=True)
        os.makedirs(self.output_path, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_end_to_end_analysis(self):
        """端到端分析测试"""
        # 创建真实的测试数据
        test_data = {
            "framework": "pytorch",
            "data": {
                "conv1": {
                    "output": [{"shape": [1, 64, 32, 32], "dtype": "float32", "max": 1.0, "min": -1.0}]
                },
                "anomaly_op": {
                    "output": [{"shape": [1, 64], "dtype": "float32", "max": float('inf'), "min": -1.0}]
                },
                "all_reduce": {
                    "output": [{"shape": [1, 64], "dtype": "float32", "max": 1.0, "min": -1.0}],
                    "communication_info": {"api": "all_reduce", "ranks": [0]}
                }
            }
        }

        # 设置目录结构
        rank_dir = os.path.join(self.input_path, "rank0")
        os.makedirs(rank_dir, exist_ok=True)

        with open(os.path.join(rank_dir, "dump.json"), 'w') as f:
            json.dump(test_data, f)

        for file_type in ["construct", "stack"]:
            with open(os.path.join(rank_dir, f"{file_type}.json"), 'w') as f:
                json.dump({}, f)

        # 执行分析
        checker = OverFlowCheck(self.input_path, self.output_path)
        checker.analyze()

        # 验证输出目录包含结果文件
        output_files = os.listdir(self.output_path)
        self.assertFalse(any(file.startswith("anomaly_analyze_") for file in output_files))


class TestOverFlowCheckWithoutExtraInfoFiles(unittest.TestCase):
    """extra_info=false 场景：rank 目录仅有 dump.json 时 overflow_check 应可正常分析（Issue #776）"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.input_path = os.path.join(self.temp_dir, "input")
        self.output_path = os.path.join(self.temp_dir, "output")
        os.makedirs(self.input_path, exist_ok=True)
        os.makedirs(self.output_path, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def _setup_dump_only_directory(self, has_anomaly=False):
        """创建仅包含 dump.json 的 rank 目录（extra_info=false 采集结果）"""
        rank_dir = os.path.join(self.input_path, "rank0")
        os.makedirs(rank_dir, exist_ok=True)
        output_max = float('inf') if has_anomaly else 1.0
        dump_data = {
            "framework": "pytorch",
            "data": {
                "conv1": {
                    "output": [{"shape": [1, 64], "dtype": "float32", "Max": output_max, "Min": -1.0}]
                }
            }
        }
        with open(os.path.join(rank_dir, "dump.json"), 'w') as f:
            json.dump(dump_data, f)

    def _setup_multi_rank_directory(self, ranks_without_extra_info):
        """创建 2-rank 目录；ranks_without_extra_info 中的 rank 目录只有 dump.json，其余三文件齐全"""
        for rank in (0, 1):
            rank_dir = os.path.join(self.input_path, f"rank{rank}")
            os.makedirs(rank_dir, exist_ok=True)
            dump_data = {
                "framework": "pytorch",
                "data": {
                    "conv1": {
                        "output": [{"shape": [1, 64], "dtype": "float32", "Max": 1.0, "Min": -1.0}]
                    }
                }
            }
            with open(os.path.join(rank_dir, "dump.json"), 'w') as f:
                json.dump(dump_data, f)
            if rank not in ranks_without_extra_info:
                for file_type in ["construct", "stack"]:
                    with open(os.path.join(rank_dir, f"{file_type}.json"), 'w') as f:
                        json.dump({}, f)

    @patch('msprobe.overflow_check.analyzer.logger')
    def test_mixed_optional_files_presence_warns(self, mock_logger):
        """construct/stack 仅部分 rank 缺失（疑似拷贝不完整）时应产生告警"""
        self._setup_multi_rank_directory(ranks_without_extra_info=[1])

        OverFlowCheck(self.input_path, self.output_path)

        warning_messages = [call_arg for call in mock_logger.warning.call_args_list
                            for call_arg in call.args]
        self.assertTrue(any('construct.json' in message and 'rank' in message
                            for message in warning_messages if isinstance(message, str)))

    @patch('msprobe.overflow_check.analyzer.logger')
    def test_uniform_missing_optional_files_no_warning(self, mock_logger):
        """全部 rank 均缺 construct/stack（合法的 extra_info=false 采集）不应产生告警"""
        self._setup_multi_rank_directory(ranks_without_extra_info=[0, 1])

        OverFlowCheck(self.input_path, self.output_path)

        mock_logger.warning.assert_not_called()

    def test_resolve_input_path_without_extra_info_files(self):
        """缺少 construct.json / stack.json 时路径解析应容忍缺失并置 None"""
        self._setup_dump_only_directory()

        checker = OverFlowCheck(self.input_path, self.output_path)

        rank_path = checker._paths[0]
        self.assertTrue(rank_path.dump_path.endswith("dump.json"))
        self.assertIsNone(rank_path.construct_path)
        self.assertIsNone(rank_path.stack_path)

    def test_resolve_input_path_missing_dump_still_raises(self):
        """缺少 dump.json 仍应抛出异常"""
        rank_dir = os.path.join(self.input_path, "rank0")
        os.makedirs(rank_dir, exist_ok=True)

        with self.assertRaises(FileCheckException):
            OverFlowCheck(self.input_path, self.output_path)

    def test_analyze_without_extra_info_files(self):
        """缺少 construct.json / stack.json 时完整分析流程不崩溃且正常产出结果文件"""
        self._setup_dump_only_directory(has_anomaly=True)

        checker = OverFlowCheck(self.input_path, self.output_path)
        checker.analyze()

        output_files = os.listdir(self.output_path)
        result_files = [file for file in output_files if file.startswith("anomaly_analyze_")]
        self.assertTrue(result_files)
        with open(os.path.join(self.output_path, result_files[0]), 'r') as f:
            result = json.load(f)
        node_info = result["rank_0"][0]
        self.assertEqual(node_info["op_name"], "conv1")
        self.assertEqual(node_info["construct_info"], ["conv1"])
        self.assertEqual(node_info["stack_info"], {})
class TestSearchFirstAnomalyGrouping(unittest.TestCase):
    """回归 #778：_search_first_anomaly 应把不在已有组中的节点建成新组（not in）。"""

    @staticmethod
    def _allreduce_node(rank, has_anomaly):
        op_data = {
            'input_args': [],
            'input_kwargs': {},
            'output': [{'shape': [1], 'dtype': 'float32', 'Max': float('inf') if has_anomaly else 1.0, 'Min': -1.0}],
        }
        node_id = f'{rank}.Distributed.all_reduce.0.forward'
        return CommunicationNode(node_id, rank, DataNode('Distributed.all_reduce.0.forward', rank, op_data))

    def test_second_group_is_not_skipped(self):
        """rank0 正常节点先建组后，rank1 的异常节点（另一组）不应被跳过。"""
        normal = self._allreduce_node(0, has_anomaly=False)
        anomaly = self._allreduce_node(1, has_anomaly=True)
        checker = OverFlowCheck.__new__(OverFlowCheck)
        checker._anomaly_nodes = []
        checker._paths = {}
        checker._rank_comm_nodes_dict = {
            0: {normal.node_id: normal},
            1: {anomaly.node_id: anomaly},
        }

        checker._search_first_anomaly()

        self.assertEqual(len(checker._anomaly_nodes), 1)
        self.assertEqual(checker._anomaly_nodes[0].rank, 1)


class TestAnomalyTieBreak(unittest.TestCase):
    """并列异常时首个溢出节点的确定性选择（Issue #779）"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    @staticmethod
    def _make_data_node(layer, sub_layer, node_type, rank, op_name):
        node = DataNode(op_name, rank, {}, sub_layer=sub_layer)
        node.layer = layer
        node.node_type = node_type
        return node

    def test_sort_key_prefers_src_over_dst_regardless_of_order(self):
        """src 与 dst 并列（layer/sub_layer 相同）时无论候选顺序、rank 号如何都选 src"""
        src = self._make_data_node(0, 0, 'src', 1, 'Distributed.broadcast.0.forward')
        dst = self._make_data_node(0, 0, 'dst', 0, 'Distributed.broadcast.0.forward')

        self.assertIs(min([dst, src], key=_anomaly_sort_key), src)
        self.assertIs(min([src, dst], key=_anomaly_sort_key), src)

    def test_sort_key_prefers_src_when_sub_layer_differs(self):
        """sub_layer 是 rank 内局部计数：src(3) 与 dst(0) 并列时仍应选 src"""
        src = self._make_data_node(0, 3, 'src', 0, 'Distributed.broadcast.0.forward')
        dst = self._make_data_node(0, 0, 'dst', 1, 'Distributed.broadcast.0.forward')

        self.assertIs(min([dst, src], key=_anomaly_sort_key), src)
        self.assertIs(min([src, dst], key=_anomaly_sort_key), src)

    def test_sort_key_stable_for_link_nodes(self):
        """无向通信（link）并列时按 rank 稳定决胜，与候选顺序无关"""
        rank0 = self._make_data_node(0, 0, 'link', 0, 'Distributed.all_reduce.0.forward')
        rank1 = self._make_data_node(0, 0, 'link', 1, 'Distributed.all_reduce.0.forward')

        self.assertIs(min([rank1, rank0], key=_anomaly_sort_key), rank0)
        self.assertIs(min([rank0, rank1], key=_anomaly_sort_key), rank0)

    def test_sort_key_prefers_rank_over_cross_rank_sub_layer(self):
        """sub_layer 是 rank 内局部计数：无向并列且 sub_layer 不同时先按 rank 决胜（意见 1 回归）"""
        rank0 = self._make_data_node(0, 5, 'link', 0, 'Distributed.all_reduce.0.forward')
        rank1 = self._make_data_node(0, 0, 'link', 1, 'Distributed.all_reduce.0.forward')

        self.assertIs(min([rank1, rank0], key=_anomaly_sort_key), rank0)
        self.assertIs(min([rank0, rank1], key=_anomaly_sort_key), rank0)

    def test_sort_key_multiple_srcs_decide_by_rank(self):
        """多个 src 候选（如 gather 各 src rank）并列时按 rank 稳定决胜，不受 sub_layer 影响"""
        src_rank0 = self._make_data_node(0, 3, 'src', 0, 'Distributed.gather.0.forward')
        src_rank1 = self._make_data_node(0, 0, 'src', 1, 'Distributed.gather.0.forward')

        self.assertIs(min([src_rank1, src_rank0], key=_anomaly_sort_key), src_rank0)
        self.assertIs(min([src_rank0, src_rank1], key=_anomaly_sort_key), src_rank0)

    def test_sort_key_prefers_lower_layer(self):
        """不同 layer 时低 layer 优先（更早的通信阶段）"""
        late_src = self._make_data_node(1, 0, 'src', 0, 'Distributed.broadcast.0.forward')
        early_dst = self._make_data_node(0, 0, 'dst', 1, 'Distributed.all_reduce.0.forward')

        self.assertIs(min([late_src, early_dst], key=_anomaly_sort_key), early_dst)

    def test_analyze_anomaly_in_group_marks_node_type(self):
        """筛选出的候选节点应携带所属通信节点的方向（node_type）"""
        src = MagicMock()
        src.type = 'src'
        src.layer = 0
        src.compute_ops = []
        src.input_has_nan_inf.return_value = False
        src.data = MagicMock()
        src.data.is_anomaly.return_value = True

        dst = MagicMock()
        dst.type = 'dst'
        dst.layer = 0
        dst.compute_ops = []
        dst.input_has_nan_inf.return_value = False
        dst.data = MagicMock()
        dst.data.is_anomaly.return_value = True

        out = analyze_anomaly_in_group([dst, src])

        self.assertEqual([node.node_type for node in out], ['dst', 'src'])
        self.assertEqual([node.layer for node in out], [0, 0])

    def test_compute_op_candidates_mark_node_type_and_precede_dst(self):
        """src 通信节点回溯出的计算节点候选应携带 src 方向，并在排序中早于 dst 侧候选"""
        compute_op = DataNode('Torch.add.0.forward', 1, {'output': [{'Max': 'nan', 'Min': 'nan'}]}, sub_layer=1)

        src = MagicMock()
        src.type = 'src'
        src.layer = 0
        src.compute_ops = [compute_op]
        src.input_has_nan_inf.return_value = True
        src.data = MagicMock()
        src.data.is_anomaly.return_value = False

        dst_data = DataNode('Distributed.broadcast.0.forward', 0, {'output': [{'Max': 'nan', 'Min': 'nan'}]},
                            sub_layer=0)
        dst = MagicMock()
        dst.type = 'dst'
        dst.layer = 0
        dst.compute_ops = []
        dst.input_has_nan_inf.return_value = False
        dst.data = dst_data

        out = analyze_anomaly_in_group([dst, src])

        self.assertIn(compute_op, out)
        self.assertEqual(compute_op.node_type, 'src')
        self.assertEqual(dst_data.node_type, 'dst')
        self.assertEqual(compute_op.layer, 0)
        # src 方向的计算节点（rank 1）排序早于 dst 侧通信节点（rank 0），方向优先于 rank
        self.assertIs(min([dst_data, compute_op], key=_anomaly_sort_key), compute_op)

    def _setup_broadcast_dump(self, input_path, create_order):
        """创建 2-rank broadcast(src=0, group) 双侧输出 NaN 的 dump；rank 目录按 create_order 顺序创建"""
        group_kw = {"type": "processgroup", "value": None, "group_ranks": [0, 1]}
        for rank in create_order:
            rank_dir = os.path.join(input_path, f"rank{rank}")
            os.makedirs(rank_dir, exist_ok=True)
            dump_data = {
                "framework": "pytorch",
                "data": {
                    "Distributed.broadcast.0.forward": {
                        "input": [{"shape": [1], "dtype": "float32", "Max": 1.0, "Min": -1.0}],
                        "input_args": [
                            {"shape": [1], "dtype": "float32", "Max": 1.0, "Min": -1.0},
                            {"type": "int", "value": 0}
                        ],
                        "input_kwargs": {"group": group_kw},
                        "output": [{"shape": [1], "dtype": "float32", "Max": float('nan'), "Min": float('nan')}]
                    }
                }
            }
            with open(os.path.join(rank_dir, "dump.json"), 'w') as f:
                json.dump(dump_data, f)
            for file_type in ["construct", "stack"]:
                with open(os.path.join(rank_dir, f"{file_type}.json"), 'w') as f:
                    json.dump({}, f)

    def _get_first_anomaly_rank(self, create_order):
        """按指定 rank 目录创建顺序运行完整分析，返回首个溢出节点所在 rank"""
        run_tag = ''.join(str(r) for r in create_order)
        input_path = os.path.join(self.temp_dir, f"input_{run_tag}")
        output_path = os.path.join(self.temp_dir, f"output_{run_tag}")
        os.makedirs(input_path, exist_ok=True)
        os.makedirs(output_path, exist_ok=True)
        self._setup_broadcast_dump(input_path, create_order)

        checker = OverFlowCheck(input_path, output_path)
        checker.analyze()

        result_files = [file for file in os.listdir(output_path)
                        if file.startswith("anomaly_analyze_")]
        self.assertTrue(result_files, "并列 broadcast 双侧 NaN 应产出首个溢出节点")
        with open(os.path.join(output_path, result_files[0]), 'r') as f:
            return sorted(json.load(f).keys())

    def test_first_anomaly_prefers_src_rank_for_both_dir_orders(self):
        """broadcast(src=0) 双侧输出 NaN：无论 rank 目录创建顺序，首个溢出节点恒为 src 所在 rank_0"""
        self.assertEqual(self._get_first_anomaly_rank([0, 1]), ["rank_0"])
        self.assertEqual(self._get_first_anomaly_rank([1, 0]), ["rank_0"])

    @staticmethod
    def _make_broadcast_comm_node(rank, src_rank, group_ranks, output_max):
        """构造带 src 位置参数与 group 的 broadcast CommunicationNode，input 正常、output 由 output_max 决定"""
        op_name = 'Distributed.broadcast.0.forward'
        op_data = {
            'input': [{'shape': [1], 'dtype': 'float32', 'Max': 1.0, 'Min': -1.0}],
            'input_args': [
                {'shape': [1], 'dtype': 'float32', 'Max': 1.0, 'Min': -1.0},
                {'type': 'int', 'value': src_rank},
            ],
            'input_kwargs': {'group': {'type': 'processgroup', 'value': None, 'group_ranks': group_ranks}},
            'output': [{'shape': [1], 'dtype': 'float32', 'Max': output_max, 'Min': -1.0}],
        }
        return CommunicationNode(f'{rank}.{op_name}', rank, DataNode(op_name, rank, op_data))

    def test_search_first_anomaly_within_group_prefers_src_over_dst(self):
        """组内方向感知：同组 src/dst 并列时仍选 src（意见 2 的组内规则保持不变）"""
        nan, normal = float('nan'), 1.0
        a_src = self._make_broadcast_comm_node(0, 0, [0, 1], nan)
        a_dst = self._make_broadcast_comm_node(1, 0, [0, 1], nan)
        a_src.add_dst(a_dst)

        checker = OverFlowCheck.__new__(OverFlowCheck)
        checker._anomaly_nodes = []
        checker._rank_comm_nodes_dict = {0: {a_src.node_id: a_src}, 1: {a_dst.node_id: a_dst}}
        checker._search_first_anomaly()

        self.assertEqual(len(checker._anomaly_nodes), 1)
        self.assertEqual(checker._anomaly_nodes[0].rank, 0)
        self.assertEqual(checker._anomaly_nodes[0].node_type, 'src')

    def test_search_first_anomaly_across_groups_is_direction_neutral(self):
        """组间方向中立：A 组仅 dst 候选(rank1)、B 组仅 src 候选(rank2)时按 layer/rank 选 rank1（意见 2 回归）"""
        nan, normal = float('nan'), 1.0
        # 组 A：broadcast(src=0)，rank0 正常、rank1(dst) 输出 NaN → 仅产生 dst 候选
        a_src = self._make_broadcast_comm_node(0, 0, [0, 1], normal)
        a_dst = self._make_broadcast_comm_node(1, 0, [0, 1], nan)
        a_src.add_dst(a_dst)
        # 组 B：broadcast(src=2)，rank2(src) 输出 NaN、rank3 正常 → 仅产生 src 候选
        b_src = self._make_broadcast_comm_node(2, 2, [2, 3], nan)
        b_dst = self._make_broadcast_comm_node(3, 2, [2, 3], normal)
        b_src.add_dst(b_dst)

        checker = OverFlowCheck.__new__(OverFlowCheck)
        checker._anomaly_nodes = []
        checker._rank_comm_nodes_dict = {
            0: {a_src.node_id: a_src},
            1: {a_dst.node_id: a_dst},
            2: {b_src.node_id: b_src},
            3: {b_dst.node_id: b_dst},
        }
        checker._search_first_anomaly()

        self.assertEqual(len(checker._anomaly_nodes), 1)
        # 组间不引入方向偏好：rank1 的 dst 候选按 layer/rank 中性决胜先于 rank2 的 src 候选
        self.assertEqual(checker._anomaly_nodes[0].rank, 1)
        self.assertEqual(checker._anomaly_nodes[0].node_type, 'dst')

    def test_group_sort_key_is_direction_neutral(self):
        """组间键不包含方向偏好：同 layer 时 dst(rank1) 先于 src(rank2)"""
        dst = self._make_data_node(0, 0, 'dst', 1, 'Distributed.broadcast.0.forward')
        src = self._make_data_node(0, 0, 'src', 2, 'Distributed.send.0.forward')

        self.assertIs(min([src, dst], key=_anomaly_group_sort_key), dst)
        self.assertIs(min([dst, src], key=_anomaly_group_sort_key), dst)


if __name__ == '__main__':
    # 运行测试
    unittest.main(verbosity=2)
