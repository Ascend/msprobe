# 昇腾 MindSpeed-RL 强化学习训练 grad_norm NaN：定位思路与防护方案

本文档介绍昇腾MindSpeed-RL强化学习训练中grad_norm出现NaN的定位思路与防护方案，通过Dump数据定位NaN产生位置、排查第0步确定性差异确认根因，并给出配置修正与compute_kl函数增加NaN防护机制的优化措施，适用于使用Mindspeed-RL进行强化学习训练的调优人员。

## 背景概述

在基于 MindSpeed-RL 框架进行大模型强化学习（RL）训练过程中，偶发梯度范数（grad_norm）出现 NaN（Not a Number）导致训练中断的问题。该问题通常表现为在特定训练步数后，模型输出层或损失计算环节出现数值异常，进而引发反向传播失败。由于 RL 训练涉及 Actor 与 Reference 模型的对齐计算，KL 散度（KL Divergence）的计算稳定性对整体训练至关重要。本文记录了一次针对此类 NaN 问题的完整排查过程及优化方案。

## 问题现象

在使用 Mindspeed-RL 进行模型训练时，观察到以下现象：

1. 训练运行至第 91 步时，`grad_norm` 变为 `NaN`，导致训练报错终止。
2. 初步怀疑为模型内部算子精度问题或梯度爆炸。

## 排查过程

### 1. 定位 NaN 产生位置

首先通过 Dump 数据工具分析梯度与损失值的传播路径，确定 NaN 产生的具体算子位置。

![Dump数据工具输出的梯度与损失值传播路径视图，显示output_layer处梯度值出现异常](../figures/cases/ascend_mindspeed_rl_gradnorm_nan_localization/dump_nan_localization_1.png)

![Dump数据中output_layer激活值与梯度的进一步定位视图，指向模型外部KL Loss计算环节异常](../figures/cases/ascend_mindspeed_rl_gradnorm_nan_localization/dump_nan_localization_2.png)

**分析结论**：

Dump 数据显示，`output_layer` 的梯度或激活值出现异常。结合 RL 训练流程，问题大概率出在模型外部计算 Loss（特别是 KL Loss）的环节，而非模型内部前向传播算子本身。

### 2. 排查“第一现场”：第 91 步是否为初始故障点

检查第 91 步附近的 Loss 日志，发现 KL Loss 计算中使用了 `clamp` 操作限制数值范围。若放开 `clamp`，KL Loss 值极大（e30+ 量级）。

**推断**：

KL Loss 过大意味着 Reference 模型（ref_logprob）与 Actor 模型（predict_logprob）的概率分布差异巨大。第 91 步出现的 NaN 可能是长期累积误差或分布偏移后的结果，而非故障的“第一现场”。因此，需要向前追溯，检查训练初期的状态。

### 3. 排查第 0 步：发现确定性差异

检查第 0 步的 KL Loss，理论上，由于 Actor 和 Reference 模型加载的是同一组初始权重，且输入相同，第 0 步的 KL Loss 应接近于 0。然而，实际观测到第 0 步 KL Loss 不为 0。

**进一步排查**：

怀疑 Actor 和 Reference 模型的前向传播（Forward）存在不一致性或确定性差异。通过检查环境变量及配置参数，发现以下关键因素：

1. 环境变量 `AIV` 的设置。
2. `ref_micro_size` 与 `micro_size` 不一致。

这两者共同导致了 Actor 和 Reference 模型在处理数据时的确定性行为差异，从而在第 0 步就产生了非零的 KL Loss。随着训练步数增加，这种初始偏差被放大，最终在第 91 步导致数值溢出并产生 NaN。

![第0步Actor与Reference模型前向传播确定性差异的对比数据，显示初始KL Loss非零](../figures/cases/ascend_mindspeed_rl_gradnorm_nan_localization/step0_determinism_diff.png)

## 问题根因

1. **配置一致性**：`ref_micro_size` 与 `micro_size` 不一致，结合特定环境变量，导致 Actor 与 Reference 模型的前向传播结果存在确定性偏差。
2. **数值稳定性**：KL Loss 计算中，当 `ref_logprob` 与 `logprob` 差异较大时，`torch.exp(kl)` 生成的 `ratio` 值极大。虽然后续通过 `clamp` 限制了 KL 散度的值，但在反向传播过程中，巨大的中间变量仍可能导致梯度溢出（NaN）。

## 解决方案

### 1. 配置修正

确保 `ref_micro_size` 与 `micro_size` 保持一致，并检查相关环境变量，消除 Actor 与 Reference 模型间的确定性差异。

### 2. 代码优化：增加 NaN 防护机制

在 `compute_kl` 函数中，除了原有的 `clamp` 操作外，增加对 KL 散度有效性的校验。若检测到样本存在 `inf` 或 `nan`，则通过掩码（mask）剔除这些异常样本，防止其污染梯度。

**优化前代码：**

```python
def compute_kl(ref_logprob, logprob):
    kl = ref_logprob - logprob
    ratio = torch.exp(kl)  # ratio 可能非常大
    kld = (ratio - kl - 1).contiguous()
    # 仅依靠clamp可能无法完全避免反向传播时的梯度溢出
    return torch.clamp(kld, min=-10, max=10)
```

**优化后代码：**

```python
def compute_kl(ref_logprob, logprob):
    kl = ref_logprob - logprob
    ratio = torch.exp(kl)  # ratio 可能非常大
    kld = (ratio - kl - 1).contiguous()
    
    # 增加有效性校验：检查kld中是否存在非有限值（inf或nan）
    valid_mask = torch.all(torch.isfinite(kld), dim=1)
    
    # 如果所有样本都无效，记录日志并返回空掩码或处理逻辑
    if valid_mask.sum() < 1:
        logger.info("All samples are invalid, skipping batch")
        # 根据具体框架要求，可能需要返回全0梯度或特殊处理
        return torch.clamp(kld, min=-10, max=10), valid_mask
    
    # 返回处理后的KL散度及有效样本掩码
    return torch.clamp(kld, min=-10, max=10), valid_mask
```

**优化说明**：

通过 `torch.isfinite` 检测 `kld` 中的异常值，并生成 `valid_mask`。在后续的损失加权或梯度计算中，利用该掩码剔除异常样本，从而保证梯度计算的数值稳定性，避免 NaN 扩散至整个模型。

