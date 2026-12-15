# 昇腾 NPU 上 qwen3vl 多模态训练首步 loss 不对齐定位与解决方案

## 背景概述

在多模态模型的多机多卡训练中，首步 loss 与业界同类环境是否对齐是前置校验项。本文记录了 qwen3vl 模型在昇腾 NPU 上训练时首步 loss 不对齐的定位过程，通过 dump 数据趋势可视化与分级可视化工具逐步缩小问题范围，最终确认根因为权重差异，为多模态训练精度对齐类问题提供参考。

## 问题现象

在 `tp4ep4pp2` 并行配置下，3 层模型在昇腾 NPU 与业界同类环境中的训练结果能够对齐；扩展到 6 层后，首步 loss 开始出现差异。

3 层模型的 loss 与 grad norm 曲线：

![image](../figures/cases/ascend_qwen3vl_first_step_loss_diff_localization/loss_gradnorm_3layer.png)

6 层模型的 loss 与 grad norm 曲线：

![image](../figures/cases/ascend_qwen3vl_first_step_loss_diff_localization/loss_gradnorm_6layer.png)

## 定位过程

采集 dump 数据，用趋势可视化的方式观察第一步训练趋势。

1. 观察 visual 部分的前向趋势，两侧能够对齐。

   ![image](../figures/cases/ascend_qwen3vl_first_step_loss_diff_localization/visual_forward_trend_aligned.png)

2. 观察 language_model 部分，发现 layers1、layers2 的 `linear_fc1` 输出对不齐；在热力图上观察，仅 rank6 两侧差异很大。

   ![image](../figures/cases/ascend_qwen3vl_first_step_loss_diff_localization/linear_fc1_rank6_heatmap_diff.png)

3. 使用分级可视化工具观察 `linear_fc1` 的差异，发现 6 卡 `linear_fc1` 部分专家权重对不上。

   ![image](../figures/cases/ascend_qwen3vl_first_step_loss_diff_localization/linear_fc1_expert_weights_diff.png)

## 问题根因

框架代码初始化加载的权重本身存在差异。加载相同权重后，训练结果满足验收标准。

![image](../figures/cases/ascend_qwen3vl_first_step_loss_diff_localization/same_weights_aligned_result.png)

## 解决方法

修改框架代码中的权重加载路径，加载同一份权重后即可对齐。
