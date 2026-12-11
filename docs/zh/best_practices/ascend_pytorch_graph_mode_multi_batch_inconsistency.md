# 昇腾NPU上PyTorch图模式推理多Batch与单Batch不一致的定位与解决

本文档介绍昇腾NPU上PyTorch图模式推理多Batch与单Batch结果不一致问题的定位与解决，记录从现象复现、数据定位到根因分析的全过程并给出算子Tiling策略适配的解决方案，适用于需要解决类似精度对齐问题的用户。

## 背景概述

在昇腾 NPU 上基于 PyTorch 的大语言模型推理场景中，图模式编译是提升吞吐的常用手段，但单 Batch 与多 Batch 推理结果不一致会影响输出确定性与下游采样。本文以 38B 参数模型为例，记录从现象复现、数据定位到根因分析的全过程，并给出算子 Tiling 策略适配的解决方案，为类似精度对齐问题提供参考。

## 1. 问题现象

在 PyTorch 推理环境中启用图模式编译，后端为 torchair。在单 Batch 与多 Batch 输入数据完全一致的情况下，发现第一个 Token 的 Logits 输出存在差异，具体表现如下：

- **单 Batch 推理**：Logits 输出符合预期，与 Eager 模式或历史稳定版本一致。
- **多 Batch 推理**：Logits 输出在特定维度上出现细微偏差，导致后续采样结果不同。

![Logits差异对比图1](../figures/cases/ascend_pytorch_graph_mode_multi_batch_inconsistency/logits_diff_1.png)
![Logits差异对比图2](../figures/cases/ascend_pytorch_graph_mode_multi_batch_inconsistency/logits_diff_2.png)

## 2. 排查与定位过程

为精准定位精度差异的来源，采用从宏观到微观、从框架到算子的分层排查策略。

### 2.1 全局数据比对与算子定位

首先切换至 Eager 模式作为基准，利用精度数据采集工具 msprobe 采集推理数据，对比单 Batch 与多 Batch 的输出差异。

通过工具定位发现，差异主要出现在 `Torch.matmul` 算子阶段。在输入数据相同的情况下，该算子的输出在多 Batch 场景下出现了不一致。

![Matmul算子数据定位](../figures/cases/ascend_pytorch_graph_mode_multi_batch_inconsistency/matmul_op_diff_localization.png)

### 2.2 细粒度数据特征分析

进一步对 `Torch.matmul.5.forward` 的输入 Tensor 进行详细比对：

1. **统计量一致性**：输入数据的 Max、Min、Mean 等统计指标在单 Batch 与多 Batch 下保持一致，说明数据分发和预处理环节正常。
2. **局部差异定位**：在数据向量中定位到局部维度存在数值不一致。
3. **上游追溯**：向前追溯发现，Matmul 算子的直接前驱层输出是一致的。由于两者之间隔了一个 FIA（Flash Attention Implementation 或类似自定义算子）算子，因此怀疑 FIA 算子在多 Batch 场景下的实现存在差异。

![FIA算子调用配置](../figures/cases/ascend_pytorch_graph_mode_multi_batch_inconsistency/fia_op_call_config.png)

### 2.3 FIA 算子专项 Dump 与分析

为验证上述假设，在工具的支持算子列表中增加 FIA 算子，重新执行推理并 Dump 全量数据。

![FIA算子全量数据比对](../figures/cases/ascend_pytorch_graph_mode_multi_batch_inconsistency/fia_op_full_dump_compare.png)

通过对比单 Batch 和多 Batch 推理中同一个 Query 的输出，确认 **FIA 算子在输入一致的情况下，输出结果存在差异**。具体差异点如下截图所示：

![FIA算子差异详情](../figures/cases/ascend_pytorch_graph_mode_multi_batch_inconsistency/fia_op_diff_detail.png)

### 2.4 单算子复现与根因分析

基于上述定位，构建 FIA 算子的单算子复现用例。在 Prefill 阶段，针对 FP16 高精度模式进行测试，成功复现了多 Batch 下的精度不一致问题。

**根因分析：**

经过算子侧深入分析，定位到问题的核心在于 **Tiling 策略在多 Batch 场景下的适配差异**：

1. **Reduce 轴切分**：在多 Batch 场景下，Reduce 轴未进行多核切分。
2. **M 轴切分差异**：由于 FIA 算子涉及下三角稀疏计算（Sparse Calculation），在多 Batch 输入时，M 轴（Batch 维度或序列长度维度）的切分策略与单 Batch 不同。
3. **粒度不一致**：这种切分策略的差异导致核内 Reduce 轴的切分粒度发生变化，进而影响了最终的计算精度。

## 3. 解决方案

针对上述根因，算子侧对 FIA 算子的 Tiling 策略进行了适配优化，并在 CANN 9.2.0 版本后得到解决：

1. **统一切分策略**：在多 Batch 场景下，调整 M 轴和 Reduce 轴的切分逻辑，确保与单 Batch 场景下的计算粒度保持一致，或引入精度补偿机制。
2. **稀疏计算优化**：针对下三角稀疏特性，优化多核间的负载均衡和数据分发，避免因切分粒度不同导致的数值误差累积。

**验证结果：**

升级至 CANN 9.2.0 版本后，重新进行单 Batch 与多 Batch 的精度比对，首 Token Logits 完全一致，问题得到解决。
