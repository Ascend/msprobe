# 基于昇腾的llama3单机精度不对齐：定位思路与规避方案

## 背景概述

在大模型长序列训练场景中，昇腾 NPU 与业界同类方案在 Loss 收敛趋势和下游任务评分上存在差异，影响训练结果的可比性。本文记录了基于 MindSpeed-LLM 框架的 NPU 长跑训练精度对齐问题的完整排查过程，涵盖数据一致性校验、融合算子验证、单算子精度对比等环节，为类似精度对齐场景提供参考。

## 问题现象

在 30 机 NPU 长跑训练中，手动跳过尖刺后 Loss 可正常收敛，但下游任务评分低于业界同类方案，未出现预期涌现效果。单机精度对齐验证显示 NPU 与业界同类方案存在差异。

单机训练配置为 TP2 DP4，启用 MCore 模式。Loss 在前几步存在差异，随后趋于一致，但在 60 步后差异逐渐增大。Grad norm 在第二步出现尖刺，且整体差异较大。

![](../figures/cases/ascend_llama3_single_node_precision_misalignment/loss_gradnorm_diff_curve.png)

## 定位过程

### 数据一致性排查

确认初始权重一致后，发现数据输入不一致：NPU 侧缺失一个数据集（数据量 4B/600B），补全后输入一致。

### 融合算子验证

#### RoPE 融合算子

怀疑 RoPE 融合算子存在精度偏差，尝试关闭后有所改善，但 500 步后差异再次上扬。

![](../figures/cases/ascend_llama3_single_node_precision_misalignment/rope_fusion_disabled_loss.png)

#### FlashAttention 算子

对 FlashAttentionScore 的 `sparse_mode` 参数（0/2/3/4）进行逐一验证，发现各模式下 Loss 完全一致。关闭 FA 后 250 步内 Loss 对齐，但训练速度过慢。

### 单算子精度验证

#### FA 算子

- 前向验证：使用现网输入存在差异，但使用业界同类方案输入时，sparse mode 0/2/3/4 输出一致
- 反向验证：与业界同类方案无差异

#### RoPE 算子

融合算子内部以 FP32 计算，精度高于小算子实现。

### 长跑验证

完成 37.2 万步（数据量 365B）和 60 万步（数据量 600B）的长跑验证。500B 数据量时结果略优于业界同类方案，但权重差异较大。

![](../figures/cases/ascend_llama3_single_node_precision_misalignment/long_run_verification_result.png)

## 工具链差异

- 业界同类方案在激活函数判断环节报错
- 业界同类方案使用 `torch.compile`，无法采集 L1 数据

## 解决方案

1. **数据对齐**：补全缺失的数据集，确保输入一致
2. **融合算子处理**：关闭 RoPE 融合算子可改善精度；FA 各 `sparse_mode` 模式无差异，可按需选用
3. **单算子验证**：通过单算子精度对比，确认融合算子内部计算精度更高，可作为后续优化方向

## 总结

本次精度对齐问题涉及数据输入、融合算子精度、框架差异等多个层面。通过逐步排查和单算子验证，确认了主要影响因素并给出可行的规避方案。后续可进一步优化融合算子精度，缩小与业界同类方案的权重差异。
