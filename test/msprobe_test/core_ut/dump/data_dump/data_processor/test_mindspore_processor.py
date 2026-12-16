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
import zlib
from concurrent.futures import Future
from unittest.mock import patch, MagicMock

import mindspore as ms
import numpy as np
from packaging.version import parse as version_parse
from mindspore import Tensor, ops, mint

from msprobe.core.common.const import Const
from msprobe.core.dump.data_dump.data_processor.mindspore_processor import MindsporeDataProcessor, TensorDataProcessor
from msprobe.mindspore.common.log import logger

# golden常量：zlib.crc32([1.0, 2.0, 3.0]的原始bf16字节) == PyTorch侧compute_crc32_from_tensor，
# 两侧单测引用同一常量，作为跨框架md5对齐契约。
BF16_BITS_CRC = "7a3c1979"
# 旧行为对照：zlib.crc32([1.0, 2.0, 3.0]的fp32字节)，用于回归校验非bf16路径不变。
FP32_BYTES_CRC = "b20e96b1"


def patch_norm(value):
    return ops.norm(value)


setattr(mint, "norm", patch_norm)


def get_tensor_layout(tensor):
    layout_dic = {}
    if hasattr(tensor.layout, "device_matrix") and tensor.layout.device_matrix is not None:
        layout_dic['Device Matrix'] = tensor.layout.device_matrix
    if hasattr(tensor.layout, "alias_name") and tensor.layout.alias_name is not None: 
        layout_dic['Alias Name'] = tensor.layout.alias_name
        interleaved = "Yes" if ("interleaved_parallel" in tensor.layout.alias_name) else "No"
        layout_dic['Interleaved'] = interleaved
    if hasattr(tensor.layout, "partial") and tensor.layout.partial is not None: 
        layout_dic['Partial'] = tensor.layout.partial
    if hasattr(tensor.layout, "tensor_map") and tensor.layout.tensor_map is not None: 
        layout_dic['Tensor Map'] = tensor.layout.tensor_map
    if hasattr(tensor.layout, "rank_list") and tensor.layout.rank_list is not None: 
        layout_dic['Rank List'] = tensor.layout.rank_list
    tensor_json['layout'] = layout_dic


class TestMindsporeDataProcessor(unittest.TestCase):
    def setUp(self):
        self.config = MagicMock()
        self.data_writer = MagicMock()
        self.processor = MindsporeDataProcessor(self.config, self.data_writer)
        self.tensor = ms.Tensor(np.array([1.0, 2.0, 3.0]).astype(np.float32))

    def test_compute_crc32_bytes_raw_bf16(self):
        # fp32数组视作bf16无损扩展而来：use_raw_bf16_bits=True时按原始bf16位计算CRC，
        # 与PyTorch侧compute_crc32_from_tensor结果一致（见BF16_BITS_CRC契约）。
        fp32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        self.assertEqual(MindsporeDataProcessor.compute_crc32_bytes(fp32, True), BF16_BITS_CRC)
        # 默认路径（非bf16）行为不变：直接对原始字节做CRC。
        self.assertEqual(MindsporeDataProcessor.compute_crc32_bytes(fp32), FP32_BYTES_CRC)
        # 非连续输入（转置视图）不抛异常，结果与连续化后一致（按逻辑元素序计算）。
        noncontig = np.arange(12, dtype=np.float32).reshape(3, 4).T
        contig = np.ascontiguousarray(noncontig)
        self.assertEqual(
            MindsporeDataProcessor.compute_crc32_bytes(noncontig, True),
            MindsporeDataProcessor.compute_crc32_bytes(contig, True),
        )

    def test_get_md5_for_tensor(self):
        tensor = ms.Tensor([1.0, 2.0, 3.0], dtype=ms.bfloat16)
        # md5（CRC-32）计算对象为tensor原始bf16位字节，与PyTorch侧语义一致。
        expected_crc32 = zlib.crc32(
            (np.array([1.0, 2.0, 3.0], dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
        )
        expected_md5 = f"{expected_crc32:08x}"
        result = self.processor.get_md5_for_tensor(tensor)
        self.assertEqual(result, expected_md5)
        self.assertEqual(result, BF16_BITS_CRC)

    def test_analyze_builtin(self):
        test_slice = slice(1, 3, None)
        expected_result = {"type": "slice", "value": [1, 3, None]}
        result = self.processor._analyze_builtin(test_slice)
        self.assertEqual(result, expected_result)

        test_int = 42
        expected_result = {"type": "int", "value": 42}
        result = self.processor._analyze_builtin(test_int)
        self.assertEqual(result, expected_result)

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_get_stat_info_float(self):
        self.config.async_dump = False
        tensor = ms.Tensor([1.0, 2.0, 3.0])
        result = self.processor.get_stat_info(tensor)
        self.assertEqual(result.max, 3.0)
        self.assertEqual(result.min, 1.0)
        self.assertEqual(result.mean, 2.0)
        self.assertEqual(result.norm, ms.ops.norm(tensor).item())

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_get_stat_info_float_async(self):
        self.config.async_dump = True
        tensor = ms.tensor([1.0, 2.0, 3.0])
        result = self.processor.get_stat_info(tensor)
        result_max = result.max
        result_min = result.min
        result_mean = result.mean
        result_norm = result.norm

        self.assertEqual(result_max.item(), 3.0)
        self.assertEqual(result_min.item(), 1.0)
        self.assertEqual(result_mean.item(), 2.0)
        self.assertEqual(result_norm.item(), ms.ops.norm(tensor).item())

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_get_stat_info_int(self):
        self.config.async_dump = False
        tensor = ms.Tensor([1, 2, 3], dtype=ms.int32)
        result = self.processor.get_stat_info(tensor)
        self.assertEqual(result.max, 3)
        self.assertEqual(result.min, 1)
        self.assertEqual(result.mean, 2)
        self.assertEqual(result.norm, ms.ops.norm(tensor).item())

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_get_stat_info_int_async(self):
        self.config.async_dump = True
        tensor = ms.tensor([1, 2, 3])
        result = self.processor.get_stat_info(tensor)

        result_max = result.max
        result_min = result.min

        self.assertEqual(result_max.item(), 3.0)
        self.assertEqual(result_min.item(), 1.0)

    def test_get_stat_info_bool(self):
        self.config.async_dump = False
        tensor = ms.Tensor([True, False, True])
        result = self.processor.get_stat_info(tensor)
        self.assertEqual(result.max, True)
        self.assertEqual(result.min, False)
        self.assertIsNone(result.mean)
        self.assertIsNone(result.norm)

    def test_get_stat_info_bool_async(self):
        self.config.async_dump = True
        tensor = ms.Tensor([True, False, True])
        result = self.processor.get_stat_info(tensor)

        result_max = result.max
        result_min = result.min

        self.assertEqual(result_max.item(), True)
        self.assertEqual(result_min.item(), False)

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_get_stat_info_negative_scalar(self):
        # 标量 tensor 的 norm 应取绝对值，保证非负
        cases = (
            (ms.Tensor(-42.0), -42.0, 42.0),
            (ms.Tensor(-7, dtype=ms.int32), -7, 7),
        )
        for tensor, expected_value, expected_norm in cases:
            with self.subTest(dtype=tensor.dtype):
                self.config.async_dump = False
                result = self.processor.get_stat_info(tensor)
                self.assertEqual(result.max.item(), expected_value)
                self.assertEqual(result.min.item(), expected_value)
                self.assertEqual(result.mean.item(), expected_value)
                self.assertEqual(result.norm.item(), expected_norm)
                self.assertGreaterEqual(result.norm.item(), 0)

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_get_stat_info_complex_scalar(self):
        # 0维复数tensor应走复数分支，四项统计均为幅值（实数），而不是落入标量分支
        self.config.async_dump = False
        tensor = ms.Tensor(np.array(3 + 4j, dtype=np.complex64))
        result = self.processor.get_stat_info(tensor)
        self.assertAlmostEqual(result.max, 5.0)
        self.assertAlmostEqual(result.min, 5.0)
        self.assertAlmostEqual(result.mean, 5.0)
        self.assertAlmostEqual(result.norm, 5.0)
        self.assertIsInstance(result.norm, float)

    @patch.object(MindsporeDataProcessor, 'get_md5_for_tensor')
    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test__analyze_tensor(self, get_md5_for_tensor):
        get_md5_for_tensor.return_value = "test_md5"
        tensor = ms.Tensor(np.array([1, 2, 3], dtype=np.int32))
        self.config.summary_mode = 'md5'
        self.config.async_dump = False
        suffix = "test_tensor"
        expected_result = {
            'type': 'mindspore.Tensor',
            'dtype': 'Int32',
            'shape': (3,)
        }
        if hasattr(tensor, "layout") and tensor.layout is not None:
            expected_result['layout'] = get_tensor_layout(tensor)
        if hasattr(tensor, "hsdp_effective_shard_size") and tensor.hsdp_effective_shard_size is not None:
            expected_result['hsdp_shard_size'] = tensor.hsdp_effective_shard_size
        result = self.processor._analyze_tensor(tensor, suffix)
        # 删除不必要的字段
        result.pop('tensor_stat_index', None)
        result.pop('md5_index', None)

        self.assertEqual(result, expected_result)

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test__analyze_tensor_md5_raw(self):
        # md5分支：bf16 tensor的CRC-32按原始bf16位计算（与PyTorch侧一致），
        # 取数通道仍为convert_bf16_to_fp32 + asnumpy，位型在worker内复原。
        self.config.summary_mode = 'md5'
        self.config.async_dump = False
        tensor = ms.Tensor([1.0, 2.0, 3.0], dtype=ms.bfloat16)
        submitted = {}

        def fake_submit(fn, *args, **kwargs):
            submitted['fn'] = fn
            submitted['args'] = args
            submitted['kwargs'] = kwargs
            future = Future()
            future.set_result(fn(*args, **kwargs))
            return future

        self.processor._crc_executor = MagicMock()
        self.processor._crc_executor.submit.side_effect = fake_submit
        self.data_writer.append_crc32_to_buffer.side_effect = lambda future: future

        result = self.processor._analyze_tensor(tensor, 'test_suffix')

        self.assertIs(submitted['fn'], MindsporeDataProcessor.compute_crc32_bytes)
        self.assertTrue(submitted['kwargs'].get('use_raw_bf16_bits'))
        # 提交的是fp32字节（取数通道不变），位型复原在compute_crc32_bytes内完成。
        np.testing.assert_array_equal(submitted['args'][0], np.array([1.0, 2.0, 3.0], dtype=np.float32))
        self.assertEqual(result[Const.MD5_INDEX].result(), BF16_BITS_CRC)

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test__analyze_tensor_md5_non_bf16(self):
        # 非bf16 dtype的md5值保持bit级不变：use_raw_bf16_bits=False走原路径。
        self.config.summary_mode = 'md5'
        self.config.async_dump = False
        tensor = ms.Tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        submitted = {}

        def fake_submit(fn, *args, **kwargs):
            submitted['kwargs'] = kwargs
            future = Future()
            future.set_result(fn(*args, **kwargs))
            return future

        self.processor._crc_executor = MagicMock()
        self.processor._crc_executor.submit.side_effect = fake_submit
        self.data_writer.append_crc32_to_buffer.side_effect = lambda future: future

        result = self.processor._analyze_tensor(tensor, 'test_suffix')

        self.assertIn('use_raw_bf16_bits', submitted['kwargs'])
        self.assertFalse(submitted['kwargs']['use_raw_bf16_bits'])
        self.assertEqual(result[Const.MD5_INDEX].result(), FP32_BYTES_CRC)


class FakeDTensor(ms.Tensor):
    """模拟接管算子分发的 ms.Tensor 子类，如 hyper-parallel DTensor。

    MindSpore 会优先将函数式算子（如 mint.max）经由实例的 __fallback__
    协议处理；未注册算子抛出的报错与 issue #757 场景一致。
    """

    def __fallback__(self, *args, **kwargs):
        raise RuntimeError("Operator does not contain parallel layout infer func.")


class TestOpDispatchTensor(unittest.TestCase):
    def setUp(self):
        self.config = MagicMock()
        self.config.async_dump = False
        self.config.summary_mode = Const.STATISTICS
        self.data_writer = MagicMock()
        self.processor = MindsporeDataProcessor(self.config, self.data_writer)
        self.dispatch_tensor = FakeDTensor(np.array([[1.0, 2.0], [3.0, 4.0]]).astype(np.float32))
        self.plain_tensor = ms.Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]).astype(np.float32))

    def test_is_op_dispatch_tensor(self):
        self.assertTrue(MindsporeDataProcessor.is_op_dispatch_tensor(self.dispatch_tensor))
        self.assertFalse(MindsporeDataProcessor.is_op_dispatch_tensor(self.plain_tensor))
        self.assertFalse(MindsporeDataProcessor.is_op_dispatch_tensor(ms.Parameter(self.plain_tensor)))

    def test_convert_common_tensor(self):
        converted = MindsporeDataProcessor.convert_common_tensor(self.dispatch_tensor)
        self.assertIs(MindsporeDataProcessor.convert_common_tensor(self.plain_tensor), self.plain_tensor)
        self.assertIsNot(converted, self.dispatch_tensor)
        self.assertIs(type(converted), ms.Tensor)
        np.testing.assert_array_equal(converted.asnumpy(), self.dispatch_tensor.asnumpy())

    def test_get_tensor_type(self):
        self.assertEqual(MindsporeDataProcessor.get_tensor_type(self.plain_tensor), 'mindspore.Tensor')
        dispatch_type = MindsporeDataProcessor.get_tensor_type(self.dispatch_tensor)
        self.assertEqual(dispatch_type, Const.MINDSPORE_DTENSOR_TYPE)
        self.assertNotEqual(dispatch_type, 'mindspore.Tensor')

    # get_stat_info 会经 mint.*/ops.* 走真实 C 算子（含 patch_norm 的 ops.norm），
    # 在 mindspore 按 numpy 1.x 编译、环境 numpy>=2.0 时触发 ABI 不兼容
    # （numpy.core.multiarray failed to import），与本文件其余统计量用例一致地跳过。
    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_analyze_tensor_with_op_dispatch_tensor(self):
        result = self.processor._analyze_tensor(self.dispatch_tensor, 'suffix')
        self.assertEqual(result['type'], Const.MINDSPORE_DTENSOR_TYPE)
        self.assertEqual(result['shape'], (2, 2))
        stat_values = self.data_writer.append_stat_to_buffer.call_args[0][0]
        self.assertEqual(stat_values[0].item(), 4.0)
        self.assertEqual(stat_values[1].item(), 1.0)

    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_analyze_tensor_with_plain_tensor_keeps_type(self):
        result = self.processor._analyze_tensor(self.plain_tensor, 'suffix')
        self.assertEqual(result['type'], 'mindspore.Tensor')


class TestTensorDataProcessor(unittest.TestCase):

    def setUp(self):
        self.config = MagicMock()
        self.data_writer = MagicMock()
        self.processor = TensorDataProcessor(self.config, self.data_writer)
        self.data_writer.dump_tensor_data_dir = "./dump_data"
        self.processor.current_api_or_module_name = "test_api"
        self.processor.api_data_category = "input"

    @patch('msprobe.core.dump.data_dump.data_processor.mindspore_processor.save_tensor_as_npy')
    @unittest.skipIf(version_parse(np.__version__) >= version_parse("2.0.0"),
                     "mindspore is not compatible with numpy >= 2.0")
    def test_analyze_tensor(self, mock_save):
        self.config.framework = "mindspore"
        self.config.async_dump = False
        tensor = ms.Tensor([1.0, 2.0, 3.0])
        suffix = 'suffix'
        result = self.processor._analyze_tensor(tensor, suffix)
        mock_save.assert_called_once()
        expected = {
            'type': 'mindspore.Tensor',
            'dtype': str(tensor.dtype),
            'shape': tensor.shape,
            'data_name': 'test_api.input.suffix.npy'
        }
        if hasattr(tensor, "layout") and tensor.layout is not None:
            expected['layout'] = get_tensor_layout(tensor)
        if hasattr(tensor, "hsdp_effective_shard_size") and tensor.hsdp_effective_shard_size is not None:
            expected['hsdp_shard_size'] = tensor.hsdp_effective_shard_size    
        result.pop('tensor_stat_index', None)
        self.assertEqual(expected, result)
