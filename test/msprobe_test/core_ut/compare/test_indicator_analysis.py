import json
import unittest
from types import SimpleNamespace

from msprobe.core.common.const import CompareConst, Const

from msprobe.core.common.exceptions import MsprobeException

from msprobe.core.compare.indicator_analysis.algorithm import (
    BaseAlgorithm,
    CRC32ErrChecker,
    CosineWarnChecker,
    DTypeErrChecker,
    InfNanErrChecker,
    OneThousandthErrChecker,
    ParametersErrChecker,
    RelativeErrChecker,
    RelativeWarnChecker,
    RequiresGradErrChecker,
    ShapeErrChecker,
    VerlShapeErrChecker,
)

from msprobe.core.compare.indicator_analysis.api_data import ApiData
from msprobe.core.compare.indicator_analysis.calculator import ApiIndicatorCalculator

from msprobe.core.compare.indicator_analysis.utils import (
    AlgorithmResult,
    CompareMode,
    IgnoreInfo,
    ResultLevel,
    divide_result_df,
    is_inf_or_nan,
    str2float,
)

SUMMARY_HEADER = CompareConst.SUMMARY_COMPARE_RESULT_HEADER

TENSOR_HEADER = CompareConst.COMPARE_RESULT_HEADER

MD5_HEADER = CompareConst.MD5_COMPARE_RESULT_HEADER

def make_row(header, name, values=None):
    """按表头构造一行数据，name 写入第一列。"""
    data = {key: "" for key in header}
    data[header[0]] = name
    if values:
        data.update(values)
    return [data[key] for key in header]

def get_cell(row, header, header_name):
    return row[header.index(header_name)]

def make_statistics_data(rows):
    return ApiData(CompareMode.STATISTICS.value, rows)

class TestIndicatorUtils(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_str2float(self):
        self.assertAlmostEqual(str2float("23.4%"), 0.234)
        self.assertAlmostEqual(str2float("5.00%"), 0.05)
        self.assertAlmostEqual(str2float(" 5.00%"), 0.05)
        self.assertEqual(str2float("abc"), 0)
        self.assertEqual(str2float(None), 0)

    def test_is_inf_or_nan(self):
        self.assertTrue(is_inf_or_nan(float("nan")))
        self.assertTrue(is_inf_or_nan(float("inf")))
        self.assertTrue(is_inf_or_nan(float("-inf")))
        self.assertFalse(is_inf_or_nan(1.0))
        self.assertTrue(is_inf_or_nan("inf"))
        self.assertTrue(is_inf_or_nan(" INF "))
        self.assertTrue(is_inf_or_nan("-inf"))
        self.assertTrue(is_inf_or_nan("nan"))
        self.assertFalse(is_inf_or_nan("1.0"))
        self.assertFalse(is_inf_or_nan(1))
        self.assertFalse(is_inf_or_nan(None))

    def test_divide_result_df_groups_rows_by_api_name(self):
        data_frame = SimpleNamespace(
            values=SimpleNamespace(tolist=lambda: [["api_a", 1], ["api_a", 2], ["api_b", 3], []]),
            columns=SimpleNamespace(get_loc=lambda name: 0),
        )

        result = divide_result_df(data_frame)

        self.assertEqual(result["api_a"], [["api_a", 1], ["api_a", 2]])
        self.assertEqual(result["api_b"], [["api_b", 3]])


class TestApiData(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_init_classifies_input_and_output_rows(self):
        input_row = make_row(SUMMARY_HEADER, "net.input.0")
        output_row = make_row(SUMMARY_HEADER, "net.output.0")
        empty_row = []

        api_data = make_statistics_data([input_row, output_row, empty_row])

        self.assertEqual(api_data.input_data, [input_row])
        self.assertEqual(api_data.output_data, [output_row])
        self.assertEqual(get_cell(input_row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.PASS)
        self.assertEqual(get_cell(input_row, SUMMARY_HEADER, CompareConst.ERROR_MESSAGE), [])

    def test_missing_bench_variants_skip_grad_check(self):
        calculator = ApiIndicatorCalculator(Const.SUMMARY, Const.PT_FRAMEWORK)
        for missing in (None, "", CompareConst.N_A, CompareConst.NAN, "nan", float("nan")):
            row = make_row(SUMMARY_HEADER, "net.output.0", {
                CompareConst.BENCH_NAME: missing,
                CompareConst.NPU_REQ_GRAD: 'True', CompareConst.BENCH_REQ_GRAD: 'False',
            })
            self.assertEqual(calculator.calculate([row]), CompareConst.WARNING)
            self.assertEqual(json.loads(row[SUMMARY_HEADER.index(CompareConst.ERROR_MESSAGE)]), [CompareConst.NO_BENCH])

    def test_tensor_preserves_upstream_message(self):
        msg = "This is empty data, can not compare."
        row = make_row(TENSOR_HEADER, "net.output.0", {CompareConst.ERROR_MESSAGE: msg})
        ApiData(CompareMode.TENSOR.value, [row])
        self.assertEqual(get_cell(row, TENSOR_HEADER, CompareConst.ERROR_MESSAGE), [msg])

    def test_missing_file_warning_respects_input_ignore(self):
        values = dict.fromkeys(CompareConst.ALL_COMPARE_INDEX, CompareConst.UNSUPPORTED)
        values[CompareConst.RESULT] = CompareConst.WARNING
        values[CompareConst.ERROR_MESSAGE] = "Bench does not have data file."
        rows = [make_row(TENSOR_HEADER, f"Torch._all_gather_base.0.forward.{k}.0", values) for k in ("input", "output")]
        self.assertEqual(ApiIndicatorCalculator(Const.ALL, Const.PT_FRAMEWORK).calculate(rows), "warning")
        self.assertEqual([get_cell(r, TENSOR_HEADER, CompareConst.RESULT) for r in rows], ["pass", "warning"])

    def test_repeated_calculation_preserves_flat_messages(self):
        calculator = ApiIndicatorCalculator(Const.SUMMARY, Const.PT_FRAMEWORK)
        for original, expected in (
            ("[]", []), (None, []), (float("nan"), []), (CompareConst.N_A, []), ("[invalid]", ["[invalid]"]),
            ("upstream", ["upstream"]), (["upstream"], ["upstream"]), ('["upstream"]', ["upstream"]),
        ):
            row = make_row(SUMMARY_HEADER, "Torch.add.0.forward.output.0", {
                CompareConst.ERROR_MESSAGE: original, CompareConst.BENCH_NAME: "bench",
                CompareConst.NPU_REQ_GRAD: 'True', CompareConst.BENCH_REQ_GRAD: 'False',
            })
            for _ in range(2):
                self.assertEqual(calculator.calculate([row]), CompareConst.ERROR)
                messages = json.loads(get_cell(row, SUMMARY_HEADER, CompareConst.ERROR_MESSAGE))
                self.assertEqual(messages, expected + [RequiresGradErrChecker().err_msg])

    def test_header_index_mapping_is_cached_by_mode(self):
        api_data = make_statistics_data([])
        expected = {name: index for index, name in enumerate(SUMMARY_HEADER)}

        self.assertEqual(api_data.get_header_index_mapping(), expected)
        self.assertIs(api_data.get_header_index_mapping(), api_data.header_index_mapping)

    def test_invalid_mode_then_raise(self):
        with self.assertRaises(MsprobeException):
            ApiData("invalid_mode", [])

    def test_get_and_set_data_by_header(self):
        row = make_row(SUMMARY_HEADER, "net.input.0")
        api_data = make_statistics_data([row])

        self.assertEqual(api_data.get_data_by_header(CompareConst.NPU_MAX, row), "")
        api_data.set_data_by_header(CompareConst.NPU_MAX, row, 9.0)
        self.assertEqual(api_data.get_data_by_header(CompareConst.NPU_MAX, row), 9.0)

    def test_set_result_keeps_higher_level(self):
        row = make_row(SUMMARY_HEADER, "net.input.0")
        api_data = make_statistics_data([row])

        api_data.set_result(row, ResultLevel.WARNING)
        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.WARNING)

        api_data.set_result(row, ResultLevel.PASS)
        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.WARNING)

        api_data.set_result(row, ResultLevel.ERROR)
        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.ERROR)

    def test_set_err_msg_appends_and_initializes(self):
        row = make_row(SUMMARY_HEADER, "net.input.0")
        api_data = make_statistics_data([row])

        api_data.set_err_msg(row, "first")
        api_data.set_err_msg(row, "second")
        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.ERROR_MESSAGE), ["first", "second"])

        api_data.set_err_msg(row, init_msg=True)
        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.ERROR_MESSAGE), [])

    def test_get_min_or_max_value(self):
        input_row = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.NORM_RELATIVE_ERR: "5.00%",
        })
        skipped_row = make_row(SUMMARY_HEADER, "net.input.1", {
            CompareConst.NORM_RELATIVE_ERR: "abc",
        })
        numeric_row = make_row(SUMMARY_HEADER, "net.input.2", {
            CompareConst.NORM_RELATIVE_ERR: 0.3,
        })
        null_row = make_row(SUMMARY_HEADER, "net.input.3", {
            CompareConst.NORM_RELATIVE_ERR: None,
        })
        api_data = make_statistics_data([input_row, skipped_row, numeric_row, null_row])

        self.assertAlmostEqual(
            api_data.get_min_or_max_value(CompareConst.NORM_RELATIVE_ERR), 0.05
        )
        self.assertAlmostEqual(
            api_data.get_min_or_max_value(CompareConst.NORM_RELATIVE_ERR, is_min=False), 0.3
        )

    def test_get_min_or_max_value_ignores_nan_and_not_available(self):
        nan_row = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.NORM_RELATIVE_ERR: CompareConst.NAN,
        })
        na_row = make_row(SUMMARY_HEADER, "net.input.1", {
            CompareConst.NORM_RELATIVE_ERR: CompareConst.N_A,
        })
        api_data = make_statistics_data([nan_row, na_row])

        self.assertEqual(api_data.get_min_or_max_value(CompareConst.NORM_RELATIVE_ERR), 1.0)
        self.assertEqual(
            api_data.get_min_or_max_value(CompareConst.NORM_RELATIVE_ERR, is_min=False), 0.0
        )


class TestInfNanErrChecker(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_npu_anomaly_marks_error(self):
        row = make_row(SUMMARY_HEADER, "net.output.0", {
            CompareConst.NPU_MAX: "inf",
            CompareConst.BENCH_MAX: 1.0,
        })
        api_data = make_statistics_data([row])

        InfNanErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.ERROR)
        self.assertIn("nan/inf", get_cell(row, SUMMARY_HEADER, CompareConst.ERROR_MESSAGE)[0])

    def test_bench_anomaly_is_ignored(self):
        row = make_row(SUMMARY_HEADER, "net.output.0", {
            CompareConst.NPU_MAX: "inf",
            CompareConst.BENCH_MAX: "nan",
        })
        api_data = make_statistics_data([row])

        InfNanErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_all_ignore_does_nothing(self):
        row = make_row(SUMMARY_HEADER, "net.output.0", {
            CompareConst.NPU_MAX: "inf",
            CompareConst.BENCH_MAX: 1.0,
        })
        api_data = make_statistics_data([row])

        InfNanErrChecker().run(api_data, IgnoreInfo.ALL_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.PASS)


class TestStatisticsCheckers(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_relative_err_checker_marks_output_error(self):
        input_row = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.NORM_RELATIVE_ERR: "5.00%",
        })
        output_row = make_row(SUMMARY_HEADER, "net.output.0", {
            CompareConst.NORM_RELATIVE_ERR: "60.00%",
        })
        api_data = make_statistics_data([input_row, output_row])

        RelativeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(output_row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.ERROR)
        self.assertIn("NormRelativeErr", get_cell(output_row, SUMMARY_HEADER, CompareConst.ERROR_MESSAGE)[0])

    def test_relative_err_checker_skips_when_input_err_is_large(self):
        input_row = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.NORM_RELATIVE_ERR: "20.00%",
        })
        output_row = make_row(SUMMARY_HEADER, "net.output.0", {
            CompareConst.NORM_RELATIVE_ERR: "60.00%",
        })
        api_data = make_statistics_data([input_row, output_row])

        RelativeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(output_row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_relative_err_checker_respects_input_ignore(self):
        output_row = make_row(SUMMARY_HEADER, "net.output.0", {
            CompareConst.NORM_RELATIVE_ERR: "60.00%",
        })
        RelativeErrChecker().run(
            make_statistics_data([output_row]), IgnoreInfo.INPUT_IGNORE, Const.PT_FRAMEWORK
        )
        self.assertEqual(get_cell(output_row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_requires_grad_checker_marks_mismatch(self):
        row = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_REQ_GRAD: "True",
            CompareConst.BENCH_REQ_GRAD: "False",
        })
        api_data = make_statistics_data([row])

        RequiresGradErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.ERROR)
        self.assertIn("Required_Grad", get_cell(row, SUMMARY_HEADER, CompareConst.ERROR_MESSAGE)[0])

    def test_parameters_checker_marks_scalar_mismatch(self):
        row = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_DTYPE: "<class 'int'>",
            CompareConst.BENCH_DTYPE: "<class 'int'>",
            CompareConst.NPU_SHAPE: "[]",
            CompareConst.NPU_MAX: 1,
            CompareConst.BENCH_MAX: 2,
        })
        api_data = make_statistics_data([row])

        ParametersErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.ERROR)
        self.assertIn("scalar parameters", get_cell(row, SUMMARY_HEADER, CompareConst.ERROR_MESSAGE)[0])

    def test_parameters_checker_skips_non_scalar(self):
        non_scalar = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_DTYPE: "<class 'int'>",
            CompareConst.BENCH_DTYPE: "<class 'int'>",
            CompareConst.NPU_SHAPE: "[2]",
            CompareConst.NPU_MAX: 1,
            CompareConst.BENCH_MAX: 2,
        })
        no_class_dtype = make_row(SUMMARY_HEADER, "net.input.1", {
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_DTYPE: "int32",
            CompareConst.BENCH_DTYPE: "int32",
            CompareConst.NPU_SHAPE: "[]",
            CompareConst.NPU_MAX: 1,
            CompareConst.BENCH_MAX: 2,
        })
        api_data = make_statistics_data([non_scalar, no_class_dtype])

        ParametersErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(non_scalar, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.PASS)
        self.assertEqual(get_cell(no_class_dtype, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.PASS)


class TestTensorCheckers(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_one_thousandth_checker_marks_output_error(self):
        input_row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.ONE_THOUSANDTH_ERR_RATIO: "95.00%",
        })
        output_row = make_row(TENSOR_HEADER, "net.output.0", {
            CompareConst.ONE_THOUSANDTH_ERR_RATIO: "5.00%",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [input_row, output_row])

        OneThousandthErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(output_row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.ERROR)

    def test_one_thousandth_checker_reports_output_in_documented_gap(self):
        """#798: input > 0.9 且 output < 0.6 应标 error（原实现误用 0.1，0.1~0.6 被漏判）。"""
        input_row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.ONE_THOUSANDTH_ERR_RATIO: "95.00%",
        })
        output_row = make_row(TENSOR_HEADER, "net.output.0", {
            CompareConst.ONE_THOUSANDTH_ERR_RATIO: "50.00%",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [input_row, output_row])

        OneThousandthErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(output_row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.ERROR)

    def test_one_thousandth_checker_output_at_threshold_stays_pass(self):
        """#798: 判定为严格小于 0.6，output 正好 0.6 不应标 error。"""
        input_row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.ONE_THOUSANDTH_ERR_RATIO: "95.00%",
        })
        output_row = make_row(TENSOR_HEADER, "net.output.0", {
            CompareConst.ONE_THOUSANDTH_ERR_RATIO: "60.00%",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [input_row, output_row])

        OneThousandthErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(output_row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_one_thousandth_checker_without_output_does_nothing(self):
        input_row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.ONE_THOUSANDTH_ERR_RATIO: "95.00%",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [input_row])

        OneThousandthErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(input_row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_dtype_checker_marks_mismatch_and_skips_qkv(self):
        mismatch = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.NPU_NAME: "npu_op",
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_DTYPE: "float16",
            CompareConst.BENCH_DTYPE: "float32",
        })
        qkv = make_row(TENSOR_HEADER, "net.input.1", {
            CompareConst.NPU_NAME: "npu_op",
            CompareConst.BENCH_NAME: "qkv_proj",
            CompareConst.NPU_DTYPE: "float16",
            CompareConst.BENCH_DTYPE: "float32",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [mismatch, qkv])

        DTypeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(mismatch, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.ERROR)
        self.assertEqual(get_cell(qkv, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_shape_checker_marks_mismatch(self):
        row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_SHAPE: "[1,2]",
            CompareConst.BENCH_SHAPE: "[2,1]",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [row])

        ShapeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.ERROR)

    def test_shape_checker_skips_none_and_unmatched(self):
        none_shape = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_SHAPE: None,
            CompareConst.BENCH_SHAPE: "[2,1]",
        })
        unmatched = make_row(TENSOR_HEADER, "net.input.1", {
            CompareConst.BENCH_NAME: CompareConst.N_A,
            CompareConst.NPU_SHAPE: "[1,2]",
            CompareConst.BENCH_SHAPE: "[2,1]",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [none_shape, unmatched])

        ShapeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(none_shape, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)
        self.assertEqual(get_cell(unmatched, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_cosine_warn_checker_marks_warning(self):
        input_row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.COSINE: 0.95,
        })
        output_row = make_row(TENSOR_HEADER, "net.output.0", {
            CompareConst.COSINE: 0.5,
        })
        api_data = ApiData(CompareMode.TENSOR.value, [input_row, output_row])

        CosineWarnChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(output_row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.WARNING)

    def test_cosine_warn_checker_without_output_does_nothing(self):
        input_row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.COSINE: 0.95,
        })
        api_data = ApiData(CompareMode.TENSOR.value, [input_row])

        CosineWarnChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(input_row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_verl_shape_checker_squeeze_shape_str(self):
        self.assertEqual(VerlShapeErrChecker.squeeze_shape_str("[1,217,1,896]"), "[217,896]")
        self.assertEqual(VerlShapeErrChecker.squeeze_shape_str("[1,1]"), "[]")


class TestVerlShapeChecker(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_shape_mismatch_marks_error(self):
        row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.NPU_NAME: "npu_op",
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_SHAPE: "[1,2]",
            CompareConst.BENCH_SHAPE: "[3,2]",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [row])

        VerlShapeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.ERROR)

    def test_fsdp_skips_aggregated_op(self):
        row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.NPU_NAME: "npu_op",
            CompareConst.BENCH_NAME: "gate_up_proj",
            CompareConst.NPU_SHAPE: "[1,2]",
            CompareConst.BENCH_SHAPE: "[3,2]",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [row])

        VerlShapeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.FSDP)

        self.assertEqual(get_cell(row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)

    def test_megatron_merges_three_dimension_shape(self):
        matched = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.NPU_NAME: "npu_op",
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_SHAPE: "[1,2,3,4]",
            CompareConst.BENCH_SHAPE: "[2,12]",
        })
        mismatch = make_row(TENSOR_HEADER, "net.input.1", {
            CompareConst.NPU_NAME: "npu_op",
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_SHAPE: "[1,2,3,4]",
            CompareConst.BENCH_SHAPE: "[6,4]",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [matched, mismatch])

        VerlShapeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.MEGATRON)

        self.assertEqual(get_cell(matched, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)
        self.assertEqual(get_cell(mismatch, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.ERROR)

    def test_not_available_rows_are_skipped(self):
        row = make_row(TENSOR_HEADER, "net.input.0", {
            CompareConst.NPU_NAME: CompareConst.N_A,
            CompareConst.BENCH_NAME: "bench_op",
            CompareConst.NPU_SHAPE: "[1,2]",
            CompareConst.BENCH_SHAPE: "[3,2]",
        })
        api_data = ApiData(CompareMode.TENSOR.value, [row])

        VerlShapeErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, TENSOR_HEADER, CompareConst.RESULT), ResultLevel.PASS)


class TestMd5AndWarningCheckers(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_crc32_checker_marks_error_on_different_md5(self):
        row = make_row(MD5_HEADER, "net.input.0", {
            CompareConst.NPU_MD5: "abc",
            CompareConst.BENCH_MD5: "def",
        })
        api_data = ApiData(CompareMode.MD5.value, [row])

        CRC32ErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, MD5_HEADER, CompareConst.RESULT), ResultLevel.ERROR)

    def test_crc32_checker_marks_warning_on_unmatched_md5(self):
        row = make_row(MD5_HEADER, "net.input.0", {
            CompareConst.NPU_MD5: CompareConst.N_A,
            CompareConst.BENCH_MD5: "def",
        })
        api_data = ApiData(CompareMode.MD5.value, [row])

        CRC32ErrChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(row, MD5_HEADER, CompareConst.RESULT), ResultLevel.WARNING)

    def test_relative_warn_checker_marks_warning_when_input_is_zero(self):
        input_row = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.NORM_RELATIVE_ERR: 0.0,
        })
        output_row = make_row(SUMMARY_HEADER, "net.output.0", {
            CompareConst.NORM_RELATIVE_ERR: 0.2,
        })
        api_data = make_statistics_data([input_row, output_row])

        RelativeWarnChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(output_row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.WARNING)

    def test_relative_warn_checker_marks_warning_when_ratio_exceeds_threshold(self):
        input_row = make_row(SUMMARY_HEADER, "net.input.0", {
            CompareConst.NORM_RELATIVE_ERR: 0.01,
        })
        output_row = make_row(SUMMARY_HEADER, "net.output.0", {
            CompareConst.NORM_RELATIVE_ERR: 0.2,
        })
        api_data = make_statistics_data([input_row, output_row])

        RelativeWarnChecker().run(api_data, IgnoreInfo.NO_IGNORE, Const.PT_FRAMEWORK)

        self.assertEqual(get_cell(output_row, SUMMARY_HEADER, CompareConst.RESULT), ResultLevel.WARNING)


class TestCheckerCollections(unittest.TestCase):
    def test_abstract_algorithm_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            BaseAlgorithm()

    def test_abstract_algorithm_default_run_body(self):
        self.assertIsNone(BaseAlgorithm.run(InfNanErrChecker(), None, None, Const.PT_FRAMEWORK))


class TestIgnoreBranches(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_all_checkers_respect_all_ignore(self):
        checkers = [
            InfNanErrChecker(),
            OneThousandthErrChecker(),
            RelativeErrChecker(),
            RequiresGradErrChecker(),
            ParametersErrChecker(),
            CRC32ErrChecker(),
            DTypeErrChecker(),
            ShapeErrChecker(),
            VerlShapeErrChecker(),
            RelativeWarnChecker(),
            CosineWarnChecker(),
        ]

        for checker in checkers:
            checker.run(make_statistics_data([]), IgnoreInfo.ALL_IGNORE, Const.PT_FRAMEWORK)

    def test_input_ignore_checkers_return_early(self):
        checkers = [
            OneThousandthErrChecker(),
            ParametersErrChecker(),
            RelativeErrChecker(),
            RelativeWarnChecker(),
            CosineWarnChecker(),
        ]

        for checker in checkers:
            checker.run(
                ApiData(CompareMode.TENSOR.value, []), IgnoreInfo.INPUT_IGNORE, Const.PT_FRAMEWORK
            )


class TestApiDataEdges(unittest.TestCase):
    def setUp(self):
        ApiData.header_index_mapping_cache.clear()

    def test_short_row_is_padded(self):
        row = make_row(SUMMARY_HEADER, "net.input.0")[:2]
        api_data = make_statistics_data([row])

        self.assertEqual(len(api_data.input_data[0]), len(SUMMARY_HEADER))

    def test_invalid_row_then_raise(self):
        api_data = make_statistics_data([])

        with self.assertRaises(MsprobeException):
            api_data.set_result([])
        with self.assertRaises(MsprobeException):
            api_data.set_err_msg([])

    def test_unknown_header_then_raise(self):
        row = make_row(SUMMARY_HEADER, "net.input.0")
        api_data = make_statistics_data([row])

        with self.assertRaises(MsprobeException):
            api_data.get_data_by_header("unknown", row)

    def test_set_err_msg_converts_string_to_list(self):
        row = make_row(SUMMARY_HEADER, "net.input.0")
        api_data = make_statistics_data([row])
        message_index = SUMMARY_HEADER.index(CompareConst.ERROR_MESSAGE)
        row[message_index] = "old"

        api_data.set_err_msg(row, "new")

        self.assertEqual(row[message_index], ["old", "new"])

    def test_get_min_or_max_value_reads_output_data(self):
        row = make_row(SUMMARY_HEADER, "net.output.0", {CompareConst.NORM_RELATIVE_ERR: 0.8})
        api_data = make_statistics_data([row])

        self.assertAlmostEqual(
            api_data.get_min_or_max_value(CompareConst.NORM_RELATIVE_ERR, is_input=False), 0.8
        )
