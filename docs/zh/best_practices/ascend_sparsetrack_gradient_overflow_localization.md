# 基于昇腾的SparseTrack模型梯度溢出定位与显式精度提升方案

本文档介绍昇腾平台上SparseTrack模型混合精度训练时梯度溢出的完整定位与改善方案，通过Dump数据抓取、单算子独立复现与Profiling时序分析明确不同硬件平台对`prod`类算子精度提升策略的差异，并给出显式精度提升的规避方法，适用于进行混合精度训练适配与精度调优的开发者。

## 背景概述

在深度学习混合精度训练场景中，算子的计算精度与数据转换顺序直接影响训练稳定性。若中间计算结果超出当前精度表示范围，极易引发梯度溢出，导致训练过程中 Loss 出现 NaN 或 Inf。本文记录了在基于开源 SparseTrack 模型进行混合精度训练适配时，遭遇梯度溢出问题的完整定位过程。通过 Dump 数据抓取、单算子独立复现与 Profiling 时序分析，明确了不同硬件平台在 `prod` 类算子精度提升（upcast）策略上的差异，并给出了工程侧可落地的规避方案，为类似跨平台精度适配问题提供参考。

## 问题描述

在基于开源 SparseTrack 模型进行混合精度训练时，发现模型在 `fp16` 精度下频繁出现梯度溢出，导致训练数百步后 Loss 变为 NaN；切换至 `bf16` 后溢出现象有所缓解但仍未完全消除，而在业界同类硬件环境下训练则保持稳定。

开源代码仓：[https://github.com/hustvl/sparsetrack](https://github.com/hustvl/sparsetrack)

![fp16混合精度训练中Loss变为NaN的现象](../figures/cases/ascend_sparsetrack_gradient_overflow_localization/training_loss_nan.png)

## 定位过程

### 查看第一步的采集数据

通过 Dump 工具采集训练初期的算子输入输出数据，发现某关键算子输入为 `float16`，输出为 `float32`（符合混合精度设定），但输出结果中已出现 `inf`。

![dump数据中该算子输入为float16、输出为float32且已出现inf](../figures/cases/ascend_sparsetrack_gradient_overflow_localization/dump_op_output_inf.png)

### 单算子复现

为精准定位问题，提取该算子进行独立复现。对比发现，在混合精度模式下，不同硬件平台对 `torch.prod` 的默认处理策略存在差异：原环境默认先将 `fp16` 数据提升至 `fp32` 再进行累乘计算，而当前环境则直接在 `fp16` 精度下完成计算后再转换至 `fp32`。在相同输入条件下，原平台输出值虽超出 `fp16` 表示范围但未超出 `fp32` 范围，计算正常；而当前环境因在低精度下直接累乘导致中间结果溢出。

![torch.prod单算子复现结果对比，不同平台精度提升策略存在差异](../figures/cases/ascend_sparsetrack_gradient_overflow_localization/prod_single_op_repro.png)

### Profiling 数据验证

结合 Profiling 工具生成的执行时序图进一步验证，确认该算子确实遵循了“先计算、后转换”的执行路径，与单算子复现结论一致。

![Profiling采集的训练初期算子执行时序总览，可看到各算子阶段的起止时间与先后顺序](../figures/cases/ascend_sparsetrack_gradient_overflow_localization/profiling_prod_timeline_1.png)
![profiling时序图中prod算子先计算后转换的执行路径](../figures/cases/ascend_sparsetrack_gradient_overflow_localization/profiling_prod_timeline_2.png)

## 问题根因

经分析，该现象源于混合精度训练场景下，不同硬件平台对 `prod` 类算子的精度提升（upcast）时机存在差异。当前环境默认在算子内部执行低精度计算后再进行精度转换，而部分标杆环境默认在算子执行前自动完成精度提升。这种底层执行策略的差异在数值累乘场景下容易引发中间结果溢出，进而导致梯度异常。

## 解决方案

为快速恢复训练稳定性，建议在代码层面对易溢出的 `prod` 算子输入进行显式精度提升。具体操作如下：

1. 通过 Dump 数据中的 `stack.json` 堆栈信息，定位到触发溢出的 `torch.prod` 调用位置。
2. 在算子调用前手动将输入张量转换为 `float32`，确保累乘过程在更高精度下进行。

**代码修改示例：**
将原代码：

```python
torch.prod(pred[:, 2:], 1)
```

修改为：

```python
torch.prod(pred[:, 2:].to(torch.float32), 1)
```

该方式可有效规避低精度累乘导致的溢出问题，保障混合精度训练的稳定性。在实际模型迁移与精度调测过程中，若遇到类似数值计算溢出场景，可优先通过 Dump 工具定位溢出算子，并结合 Profiling 分析执行路径，通过显式类型转换或调整计算顺序进行适配。
