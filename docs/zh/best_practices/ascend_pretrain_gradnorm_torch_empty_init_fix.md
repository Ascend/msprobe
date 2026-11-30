# 基于昇腾的大模型预训练 grad_norm 异常：torch.empty 初始化问题定位与修复

## 1. 背景概述

在大模型预训练过程中，`grad_norm`（梯度范数）是衡量模型训练稳定性的重要指标。正常情况下，预训练初期的梯度应处于合理区间；若 `grad_norm` 数值异常偏大，通常意味着模型初始化不当、数值计算溢出或梯度传播存在异常，可能导致训练发散、Loss 震荡甚至无法收敛。本文记录了一例因权重初始化方式不当导致 `grad_norm` 异常偏高的问题排查与解决过程，为类似场景提供参考。

## 2. 问题现象

在大模型预训练实验中，当不加载预训练权重（即从零开始训练）时，观察到首个 Step 的 `grad_norm` 数值异常偏高，远超正常预期范围。该现象表明模型初始状态下的梯度分布存在异常，影响了训练的稳定性。

## 3. 问题定位过程

### 3.1 数据 Dump 与差异分析

为定位异常梯度的来源，使用 `msprobe` 工具对首个 Step 的训练数据进行 Dump 分析，并与正常情况下的数据进行对比，重点排查差异节点。

分析结果显示，部分参数权重在初始化阶段即存在异常值，导致后续反向传播时梯度被放大。具体异常节点分布如下图所示：

![](../figures/cases/ascend_pretrain_gradnorm_torch_empty_init_fix/dump_abnormal_weight_nodes.png)

### 3.2 代码审查与根因分析

针对 Dump 中发现的异常权重节点，进一步审查对应的模型代码，发现该部分权重的初始化逻辑使用了 `torch.empty`。

**根因分析：**

`torch.empty` 仅分配内存空间而不进行初始化，其内部数据为未定义的随机值。在深度学习框架中，直接使用未初始化的张量作为权重，会导致前向传播和反向传播过程中的数值极不稳定，进而引发梯度范数（`grad_norm`）异常飙升。

### 3.3 解决方案

为确保模型训练的数值稳定性，需将权重初始化方式修改为标准的初始化方法（如 `torch.nn.init.kaiming_uniform_` 或 `torch.nn.init.normal_` 等，具体取决于层类型），以赋予权重合理的初始分布。

具体代码修改如下：

```python
## 修改前
weight = torch.empty(...)

## 修改后
weight = torch.empty(...)
torch.nn.init.kaiming_uniform_(weight, a=math.sqrt(5)) # 示例：使用 Kaiming 初始化
```

## 4. 最终结果

完成代码修改后，重新拉起实验进行验证。观察训练日志发现，`grad_norm` 数值回归正常范围，模型训练过程稳定，Loss 下降趋势符合预期。最终实验结果如下图所示：

![](../figures/cases/ascend_pretrain_gradnorm_torch_empty_init_fix/fixed_gradnorm_result.png)

## 5. 总结与建议

本案例表明，在大模型从零预训练场景中，权重的正确初始化至关重要。

- **避免使用 `torch.empty`**：除非有特殊的性能优化需求且后续立即进行确定性赋值，否则不应直接使用 `torch.empty` 初始化模型权重。
- **规范初始化策略**：应根据网络层类型（如 Linear、Conv、Embedding 等）选择合适的初始化算法（如 Xavier、Kaiming、Normal 等），以确保初始梯度分布的合理性。
- **监控关键指标**：在训练初期密切监控 `grad_norm` 和 `loss` 的变化，一旦发现异常尖刺或数值过大，应及时通过 Dump 工具定位具体算子或参数节点。

