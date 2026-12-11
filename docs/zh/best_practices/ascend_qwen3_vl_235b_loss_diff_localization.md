# 基于昇腾的Qwen3-VL-235B Loss对不齐问题定位与解决实践

## 1. 背景概述

在大模型迁移至NPU平台的过程中，Loss 对齐是衡量 NPU 与参考平台计算一致性的关键指标。在 Qwen3-VL-235B 模型的预训练与 SFT（Supervised Fine-Tuning）适配中，SFT 阶段的 Loss 差异显著超出允许范围，导致下游评测指标不达标。

本文记录了从梯度范数（Grad Norm）与梯度累计差异入手，逐步定位到框架权重初始化分支异常，并最终通过修正配置参数解决该问题的完整过程，为同类大模型迁移中的精度对齐问题提供参考。

## 2. 问题现象

在端到端（E2E）训练测试中，预训练阶段的Loss差异尚在可控范围内，但 SFT 阶段的 Loss 差异明显高于预期阈值，直接导致下游评测结果不达标。

## 3. 定位过程

### 3.1 初步排查：控制变量与数据采样

首先，确保初始权重在NPU与参考平台端保持一致。在此条件下，预训练 Loss 差异较小，但 SFT 的 Loss 差异依然显著，因此将排查重点锁定在 SFT 阶段。

采集首步（Step 0）的训练数据进行分析，发现虽然首步Loss差异较小，但梯度范数（Grad Norm）存在较大差异。为此，采集了首步的 Dump 数据进行深入分析。

在64卡采集过程中，部分节点因报错导致数据缺失，但后 64 卡数据正常。通过分析 Rank 64 的数据，发现其梯度差异较小；然而，Rank 65、66、67 的梯度在 NPU 上显示为全 0，而在参考平台上存在正常数值。鉴于这些 Rank 属于同一 Tensor Parallel（TP）组，怀疑问题与 TP 相关的梯度处理逻辑有关。

![Rank 64至67的梯度范数对比：Rank 65、66、67的梯度在NPU上为全0，参考平台显示正常数值](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/tp_rank_grad_zero.png)

### 3.2 深入分析：梯度累计与裁剪逻辑

通过查看相关API的调用堆栈，进一步分析了梯度计算的流程。

![梯度计算调用堆栈片段1：从梯度累计入口追溯至梯度范数计算的调用层级](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/grad_stack_analysis_1.png)

![梯度计算调用堆栈片段2：梯度范数汇总传递至梯度裁剪系数的调用层级](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/grad_stack_analysis_2.png)

![梯度计算调用堆栈片段3：梯度裁剪系数参与参数梯度缩放的调用层级](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/grad_stack_analysis_3.png)

![梯度计算调用堆栈片段4：参数梯度缩放阶段的调用层级与入参](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/grad_stack_analysis_4.png)

![梯度计算调用堆栈片段5：梯度裁剪分支判断的调用层级](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/grad_stack_analysis_5.png)

![梯度计算调用堆栈片段6：主梯度获取方法get_main_grads_for_grad_norm的调用层级](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/grad_stack_analysis_6.png)

![梯度计算调用堆栈片段7：梯度范数统计输出的收尾调用层级](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/grad_stack_analysis_7.png)

分析表明，梯度累计的差异直接影响了 `total_gradnorm` 的计算，进而影响梯度裁剪系数（`clip_coeff`），最终导致缩放后的参数梯度出现偏差。

初步怀疑与 `use_precision_aware_optimizer` 参数有关。经确认，参考平台端开启了该参数而NPU端未开启，但代码审查显示该参数主要影响精度而非梯度累计逻辑。在 `get_main_grads_for_grad_norm` 方法中，排除了 `grad_not_none` 条件的影响。NPU 端梯度累计缺失的原因可能指向 `is_not_shared` 或 `is_not_tp_duplicate` 逻辑。

![TP重复参数检查方法代码截图：展示is_not_tp_duplicate判断逻辑与各卡返回值](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/param_tp_duplicate_check.jpg)

结合现象分析，NPU上的梯度并非完全为0，而是缺失了部分 TP 组的梯度。进一步检查 `param_is_not_tensor_parallel_duplicate` 方法发现，并非所有卡都返回 `false`，Rank 0 返回 `true`，这与代码行为一致。由此推断，问题根源在于 `is_not_tp_duplicate` 为 `false`，即参数未正确设置 `tensor_model_parallel` 属性或该属性值为 `false`。

### 3.3 根因定位：框架初始化配置异常

为了查明为何NPU上参数的 `tensor_model_parallel` 属性异常，深入检查了框架代码及初始化分支。

最终定位到 `ms-swift` 框架中的 `megatron_args.py` 文件。其中 `no_initialization` 参数的错误配置导致 `perform_initialization=False`（默认为 `True`）。

![megatron_args.py中no_initialization参数配置截图，导致初始化被跳过](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/megatron_args_no_initialization.jpg)

![megatron_args.py中perform_initialization参数定义代码截图，默认值为True](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/perform_initialization_code.jpg)

**具体逻辑链路如下：**

1. 由于 `no_initialization` 配置错误，导致 `perform_initialization=False`。
2. Megatron在创建TP Linear权重时，跳过了 `_initialize_affine_weight_gpu()` 初始化函数。
3. 这导致权重未设置 `tensor_model_parallel=True` 属性。
4. 在后续 `training.py` 中，该属性被默认补值为 `False`。
5. 这使得 `param_is_not_tensor_parallel_duplicate()` 仅在TP Rank 0时返回 `True`，其他 TP Rank 的梯度被过滤。
6. 最终，NPU端的 `total_gradnorm` 仅累计了 TP Rank 0 的梯度，造成梯度裁剪结果异常，进而引发 Loss 差异。

### 3.4 回归验证

修正上述配置后，重新进行训练测试。结果显示，首步Grad Norm已实现对齐。虽然端到端 Loss 仍存在微小差异，但下游评测指标已完全达标，满足上线要求。

![image-viewer](../figures/cases/ascend_qwen3_vl_235b_loss_diff_localization/gradnorm_aligned_verification.png)

## 4. 问题根因

综合上述定位过程，本次Loss对不齐的根因是：框架初始化配置异常，导致 Tensor Parallel（TP）权重的 `tensor_model_parallel` 属性未正确设置，进而引发梯度累计逻辑偏差。

具体而言，`perform_initialization` 实际生效值为 `False`，Megatron在创建TP Linear权重时跳过了 `_initialize_affine_weight_gpu()` 初始化函数，导致 TP 权重未设置 `tensor_model_parallel=True` 属性，在 `training.py` 中被默认补值为 `False`。这使得 `param_is_not_tensor_parallel_duplicate()` 仅在 TP Rank 0 时返回 `True`，其他 TP Rank 的梯度被过滤，`total_gradnorm` 仅累计 TP Rank 0 的梯度，梯度裁剪结果异常，最终引发 Loss 差异。

## 5. 解决方案

修改第三方库 `modelscope/ms-swift` 中的 `swift/megatron/arguments/megatron_args.py` 文件，将 `perform_initialization` 的默认值由 `False` 修改为 `True`：

```python
## 修改前
perform_initialization: bool = False

## 修改后
perform_initialization: bool = True
```

修改后，Megatron在创建TP Linear权重时正常执行初始化流程，TP 权重正确设置 `tensor_model_parallel=True` 属性，各 TP Rank 的梯度均正常参与 `total_gradnorm` 的累计，梯度裁剪恢复正常，Loss 实现对齐。

