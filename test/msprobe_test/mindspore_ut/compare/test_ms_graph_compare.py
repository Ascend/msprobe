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

# coding=utf-8
import csv
import os
import shutil
import unittest
import argparse
import numpy as np
from msprobe.mindspore.compare.ms_graph_compare import GraphMSComparator, npy_data_read

base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        'test_ms_graph_compare.0.0.4.16.version')


def generate_npy_data(path):
    data_path = os.path.join(path, 'rank_0/mnist/0/0')
    os.makedirs(data_path, exist_ok=True)
    array = np.full((10, 10), 44, dtype=np.float16)
    file_name = os.path.join(data_path, "op_type.op_1.0.0.1721724968854345.input.0.DefaultFormat.npy")

    np.save(file_name, array)


def generate_multi_npy_data(path):
    data_path = os.path.join(path, 'rank_0/mnist/0/0')
    os.makedirs(data_path, exist_ok=True)
    array = np.full((10, 10), 44, dtype=np.float16)
    # 按时间戳降序落盘，模拟目录物理顺序与算子执行顺序不一致的情况
    for timestamp in (1721724968854345, 1721724968854111, 1721724968854222):
        file_name = os.path.join(
            data_path, f"op_type.op_1.0.0.{timestamp}.input.0.DefaultFormat.npy")
        np.save(file_name, array)


def generate_bench_only_npy_data(path):
    data_path = os.path.join(path, 'rank_0/mnist/0/0')
    os.makedirs(data_path, exist_ok=True)
    array = np.full((10, 10), 44, dtype=np.float16)
    # bench 侧独有算子：同一算子的两个 slot 共享同一时间戳，且按 slot 名逆序落盘，
    # 构造"时间戳并列 + NPU 名为空串"的排序键并列场景
    for slot in ('input.1', 'input.0'):
        file_name = os.path.join(
            data_path, f"op_type.op_2.0.0.1721724968854444.{slot}.DefaultFormat.npy")
        np.save(file_name, array)


def generate_csv_data(path):
    data_path = os.path.join(path, 'rank_0/mnist/0/0')
    os.makedirs(data_path, exist_ok=True)
    file_name = os.path.join(data_path, f"statistic.csv")

    name_list = ['Op Type', 'Op Name', 'Task ID', 'Stream ID', 'Timestamp', 'IO', 'Slot', 'Data Size', 'Data Type',
                 'Shape', 'Max Value', 'Min Value', 'Avg Value', 'L2Norm Value']

    data = ['RefData', 'Default_Switch-op1_kernel_graph1_Data_86', 185, 41, 1724813943439680, 'output', 0, 16384,
            'float32', -4096, 1.00008, 0.999916, 1, 63.9995]

    with open(file_name, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(name_list)
        writer.writerow(data)


class TestNpyDataRead(unittest.TestCase):

    def test_full_path_with_dots_in_parent_directory(self):
        file_name = 'op_type.op_1.0.0.1721724968854345.input.0.DefaultFormat.npy'
        for parent in ('runner_00416', '0.0.4.16.version'):
            with self.subTest(parent=parent):
                data_path = os.path.abspath(os.path.join(parent, 'rank_0', 'mnist', '0', '0'))
                full_path = os.path.join(data_path, file_name)
                self.assertEqual(
                    npy_data_read(data_path, [full_path], {}),
                    [[full_path, 'op_1.0.input.0', 1721724968854345]],
                )

    def test_full_path_uses_filename_mapping(self):
        data_path = os.path.abspath(os.path.join('0.0.4.16.version', 'rank_0', 'mnist', '0', '0'))
        full_path = os.path.join(data_path, '0.npy')
        mapping = {'0.npy': 'op_type.op_1.0.0.1721724968854345.input.0.DefaultFormat.npy'}
        self.assertEqual(
            npy_data_read(data_path, [full_path], mapping),
            [[full_path, 'op_1.0.input.0', 1721724968854345]],
        )


class TestMsGraphCompare(unittest.TestCase):

    def setUp(self):
        self.npu_data_path = os.path.join(base_dir, 'npu_data')
        self.bench_data_path = os.path.join(base_dir, 'bench_data')
        self.output_path = os.path.join(base_dir, "compare_result")
        os.makedirs(base_dir, mode=0o750, exist_ok=True)
        os.makedirs(self.npu_data_path, mode=0o750, exist_ok=True)
        os.makedirs(self.bench_data_path, mode=0o750, exist_ok=True)
        os.makedirs(self.output_path, mode=0o750, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.npu_data_path):
            shutil.rmtree(self.npu_data_path)
        if os.path.exists(self.bench_data_path):
            shutil.rmtree(self.bench_data_path)
        if os.path.exists(self.output_path):
            shutil.rmtree(self.output_path)
        if os.path.exists(base_dir):
            shutil.rmtree(base_dir)

    def test_npy_mode(self):
        generate_npy_data(self.npu_data_path)
        generate_npy_data(self.bench_data_path)

        args = argparse.Namespace(
            target_path=self.npu_data_path,
            golden_path=self.bench_data_path,
            output_path=self.output_path,
            xlsx=False,
            rank=[],
            step=[]
        )
        ms_graph_comparator = GraphMSComparator(args)
        ms_graph_comparator.compare_core()

        compare_result_db, mode = ms_graph_comparator.compare_process(0, 0)
        compare_result_db = ms_graph_comparator.compare_ops(compare_result_db, mode)
        result = str(compare_result_db.values.tolist())

        files = os.listdir(self.output_path)
        op_name = 'op_type.op_1.0.0.1721724968854345.input.0.DefaultFormat.npy'
        npu_file_path = os.path.join(self.npu_data_path, f'rank_0/mnist/0/0/{op_name}')
        bench_file_path = os.path.join(self.bench_data_path, f'rank_0/mnist/0/0/{op_name}')

        result_correct = (
            f"[['{npu_file_path}', '{bench_file_path}', dtype('float16'), dtype('float16'), (10, 10), (10, 10), "
            f"44.0, 44.0, 44.0, inf, 44.0, 44.0, 44.0, inf, 'Yes', '', 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]]")

        self.assertNotEqual(len(files), 0)
        self.assertEqual(result, result_correct)

    def test_npy_mode_output_sorted_by_timestamp(self):
        generate_multi_npy_data(self.npu_data_path)
        generate_multi_npy_data(self.bench_data_path)

        args = argparse.Namespace(
            target_path=self.npu_data_path,
            golden_path=self.bench_data_path,
            output_path=self.output_path,
            xlsx=False,
            rank=[],
            step=[]
        )
        ms_graph_comparator = GraphMSComparator(args)
        ms_graph_comparator.compare_core()
        compare_result_db, mode = ms_graph_comparator.compare_process(0, 0)

        timestamps = compare_result_db['TimeStamp_x'].tolist()
        self.assertEqual(len(timestamps), 3)
        # 输出行序应按算子执行时间戳升序，与 dump 文件落盘顺序、pandas 版本均无关
        self.assertEqual(timestamps, sorted(timestamps))

    def test_npy_mode_bench_only_rows_sorted_by_name(self):
        generate_multi_npy_data(self.npu_data_path)
        generate_multi_npy_data(self.bench_data_path)
        generate_bench_only_npy_data(self.bench_data_path)

        args = argparse.Namespace(
            target_path=self.npu_data_path,
            golden_path=self.bench_data_path,
            output_path=self.output_path,
            xlsx=False,
            rank=[],
            step=[]
        )
        ms_graph_comparator = GraphMSComparator(args)
        ms_graph_comparator.compare_core()
        compare_result_db, mode = ms_graph_comparator.compare_process(0, 0)

        # 全部行按算子执行时间戳升序（缺失侧时间戳取另一侧）
        timestamps = [
            int(n) if str(n) != 'nan' else int(b)
            for n, b in zip(compare_result_db['TimeStamp_x'], compare_result_db['TimeStamp_y'])]
        self.assertEqual(len(timestamps), 5)
        self.assertEqual(timestamps, sorted(timestamps))

        # bench 侧独有行（NPU Name 为空串）时间戳并列时按 Bench Name 升序，
        # 不随落盘顺序（input.1 先落盘）与 pandas 版本回退到 merge 行序
        bench_only_names = [str(b) for b in compare_result_db['Bench Name'] if 'op_2.' in str(b)]
        self.assertEqual(len(bench_only_names), 2)
        self.assertEqual(bench_only_names, sorted(bench_only_names))

    def test_statistic_mode(self):
        generate_csv_data(self.npu_data_path)
        generate_csv_data(self.bench_data_path)

        args = argparse.Namespace(
            target_path=self.npu_data_path,
            golden_path=self.bench_data_path,
            output_path=self.output_path,
            xlsx=False,
            rank=[],
            step=[]
        )
        ms_graph_comparator = GraphMSComparator(args)
        compare_result_db, mode = ms_graph_comparator.compare_process(0, 0)
        compare_result_db = ms_graph_comparator.compare_ops(compare_result_db, mode)
        result = compare_result_db.values.tolist()

        op_name = 'Default_Switch-op1_kernel_graph1_Data_86.185.output.0'
        npu_file_path = os.path.join(self.npu_data_path, 'rank_0/mnist/0/0/statistic.csv')
        bench_file_path = os.path.join(self.bench_data_path, 'rank_0/mnist/0/0/statistic.csv')
        npu_name = f'{op_name}'
        bench_name = f'{op_name}'
        npu_csv_file = f'{npu_file_path}'
        bench_csv_file = f'{bench_file_path}'

        result_correct = [
            [npu_name, bench_name, 'float32', 'float32', '-4096', '-4096', 1.0000799894332886, 0.9999160170555115, 1.0,
             63.9995002746582, 1.0000799894332886, 0.9999160170555115, 1.0, 63.9995002746582, 'Yes', '', 0.0, 0.0, 0.0,
             0.0, '0.0%', '0.0%', '0.0%', '0.0%',
             npu_csv_file, bench_csv_file
             ]
        ]

        self.assertListEqual(result, result_correct)
