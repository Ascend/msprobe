# 昇腾平台DeepSeek-R1 671B训练gnorm异常：定位与修复实践

本文档介绍昇腾平台DeepSeek-R1 671B模型预训练中gnorm异常偏大的定位与修复过程，涵盖控制变量排查、根因分析与解决方案验证，适用于在大规模分布式训练中遇到梯度异常的训练与框架开发人员。

## 背景概述

在大规模分布式训练中，梯度范数（gnorm）异常是影响模型收敛的关键问题之一。本文记录了在昇腾 Atlas 800T A2 平台上，使用 MindSpeed-LLM 框架预训练 DeepSeek-R1 671B 模型时遇到 gnorm 异常激增的排查与解决过程。通过控制变量定位到 DualPipe 与 MTP 组合场景下的 Loss Scaling 适配问题，并给出修复方案，为类似大规模训练场景提供参考。

## 问题现象

在预训练初期，监控数据显示 gnorm 整体偏大，且通过 Dump 数据发现部分网络层的梯度值出现极端异常，量级远超正常范围。为了复现并量化该问题，我们在 tp8pp8ep4 切分、8k 序列长度下进行了多组对比实验（分别使用 1024 卡 / 512 卡、R1 / 随机权重初始化、英文维基百科 / 测试集）：

* R1 权重初始化：gnorm 初始偏大，随训练步数增加缓慢下降，但收敛过程异常；
* 随机权重初始化：训练首步即出现 gnorm 异常偏大。

整体来看，不同配置下均存在 gnorm 异常偏大的现象。

**环境配置信息：**

* **软件栈**：
  * Torch: 2.1.0
  * Torch_npu: 2.1.0.post12
  * MindSpeed-LLM: `9930a5057acdd1976bce10f49d87b34b8d52c03`
  * CANN: 8.1.rc1
  * MindSpeed: `ca70c1338f1b3d1ce46a0ea426e5779ae1312e2e`
  * Megatron-LM: `core_r0.8.0`
* **硬件平台**：Atlas 800T A2
* **训练平台**：ModelArts
* **存储平台**：OBS
* **模型权重**：DeepSeek-R1-0528

## 排查过程

为了定位导致梯度异常的根本原因，我们采用控制变量法，逐步关闭 MindSpeed 的新特性进行对比测试。

### 特性开关对比

首先启用了 MindSpeed 的新特性，包括 **DualPipe**（动态流水线并行）和 **CoC Fusion Kernel**（算子融合），并记录了初始梯度表现。随后单独关闭 DualPipe 特性，观察梯度变化。

**测试结果：**

* **开启 DualPipe + CoC Fusion**：前几步梯度范数（Grad Norm）出现异常波动，数值远超正常范围。
* **单独关闭 DualPipe**：前几步梯度范数恢复正常，稳定在正常范围内。

基于上述对比，基本可以确定问题与 DualPipe 特性的计算逻辑有关。

### 深入分析

在确认 DualPipe 为关键影响因素后，进一步分析了 DualPipe 结合 MTP（Multi-Token Prediction）场景下的计算图逻辑。发现该场景下，Loss 的计算与反向传播过程中的缩放因子（Scaler）处理需完善，梯度在反向传播过程中未能正确缩放，从而引发数值溢出。

## 根因分析

经过代码审查与逻辑验证，确定导致梯度异常的主要原因如下：

1. **主要原因：DualPipe + MTP 场景下 Loss Scaler 适配需完善**
   在 MindSpeed-LLM 框架中，当启用 DualPipe 流水线并行并结合 MTP 多令牌预测特性时，该特定计算路径需要补充 Loss Scaling 适配。Loss Scaler 用于在混合精度训练或处理大梯度时动态调整损失值，防止下溢或上溢；该路径下适配需完善会导致梯度无法正确缩放。

   * **修复方案**：已在 MindSpeed-LLM 中补充相应的 Loss Scaler 逻辑。
   * **相关 PR**：[MindSpeed-LLM Pull Request #2814](https://gitee.com/ascend/MindSpeed-LLM/pulls/2814)
2. **次要原因：Loss Mask 支持有待完善**
   在部分序列填充或特定 Mask 场景下，若 Loss Mask 支持不完善，可能导致无效 Token 的梯度参与计算，间接影响梯度的稳定性。

   * **修复方案**：优化了 Loss Mask 的处理逻辑，确保仅有效 Token 参与梯度计算。
   * **相关 PR**：[MindSpeed Pull Request #2434](https://gitee.com/ascend/MindSpeed/pulls/2434)

## 解决方案与验证

针对上述根因，我们应用了相应的代码修复补丁，并重新进行了全量测试。

**验证结果：**

* 应用修复后，在 tp8pp8ep4 配置下，1024 卡训练 DeepSeek-R1 模型，gnorm 在训练初期迅速下降并稳定在合理区间。
* 随机初始化权重的实验组中，梯度爆炸现象消失，训练流程可正常启动并收敛。

## 总结

在大规模分布式训练场景中，特别是使用 Advanced Pipeline Parallelism（如 DualPipe）结合复杂预测任务（如 MTP）时，需特别注意 Loss Scaling 和 Mask 机制的完整性。本文记录的案例表明，通过完善框架层面的数值稳定性保障机制，可以有效解决 DeepSeek-R1 等大模型在昇腾平台上的预训练梯度异常问题。

建议在升级至包含上述修复版本的 MindSpeed-LLM 后，重新进行模型训练验证。
