# 昇腾环境下 MindSpeed-LLM 与 LLaMA-Factory loss 对不齐问题定位与解决方案

## 背景概述

在昇腾生态中，不同训练框架（如 MindSpeed-LLM 与 LLaMA-Factory）对同一模型进行微调时，可能出现 loss 对不齐的情况，进而影响下游任务评估结果。本文以 qwen2.5-1.5b 微调为例，系统比对两框架在前向、反向与优化器层面的差异，完整复现了逐层定位并修复 loss 偏差的过程，为跨框架一致性验证提供参考。

## 问题背景

下游任务评估中，MindSpeed-LLM（下文简称 ms）微调模型的评分下降比较明显，而 LLaMA-Factory（下文简称 la）评分正常。对比两侧训练过程，发现 loss 对不上，本文以 qwen2.5-1.5b 微调为例开展定位。

loss 差异：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/loss_diff_overview.png)

前几步 loss 差异：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/loss_diff_first_steps.png)

**环境**

版本配套：

- python=python3.10.15
- torch=2.1.0
- transformers=4.43.2
- cann=8.0.0

训练规模：Atlas 800I A2单机八卡

## 定位过程

### step1：开源数据集 loss 比对

MindSpeed-LLM 与 `llamafactory-cli` 的 loss 对比：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/loss_ms_vs_llamafactory.png)

MindSpeed-LLM 与 DeepSpeed 的 loss 对比：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/loss_ms_vs_deepspeed.png)

模型在开源数据集上的 loss 基本上能对齐。

### step2：通过不同 ZeRO stage 配置实验，查看 loss 差异

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/zero_stage_loss_diff.png)

### step3：修改 atten_weights 计算实现，查看 loss 差异

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/atten_weights_impl_loss_diff.png)

修改 LLaMA-Factory 的 atten_weights 计算实现后，发现 loss 差异减小。

### step4：通过 dump API 导出现网真实数据，查看差异

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/dump_input_md5_aligned.png)

LA `layers.0.linear_q.input` 与 MS `layers.0.linear_qkv.input` 的 dump 数据 MD5 一致。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/dump_output_stats_small_diff.png)

LA `layers.0.linear_q.output` 与 MS `layers.0.q_layernorm.input` 的统计量存在小差异，Linear 计算可能有影响。

### step5：对比 dump 和重新计算数据

attention 情况：query_group=2，head=12，hidden_per_head=128

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/attention_gqa_config.png)

Qwen Attention 使用 GQA 配置（12 个 Q head，2 组 KV，head 维度 128）。发现单独拿保存的 Linear 权重重新计算输出，与模型完整 forward 保存的输出不一致，因此怀疑 checkpoint 中的权重或者权重切分/恢复逻辑存在问题。由于 ZeRO-3 会在 forward 前将分片参数聚合成完整参数，forward 后再重新切分，所以可能是 ZeRO-3 参数聚合过程导致 Linear 实际使用的 weight 和保存 weight 不一致。

比对 MindSpeed-LLM 和 LLaMA-Factory 的 q，完全一致。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/q_weights_aligned.png)

### step6：怀疑 FA（融合 Attention 算子）

由于 TP1/PP1 配置下关闭 FA 后在第二个 step 出现 OOM，因此调整为 TP1/PP2 配置进行对比实验。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/fa_disabled_exp_1.png)

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/fa_disabled_exp_2.png)

结果显示：关闭 FA 后，MindSpeed-LLM 与 LLaMA-Factory 首 step loss 差异明显降低，说明 FA 融合算子可能引入了一部分数值偏差；但随着训练迭代增加，loss 误差仍逐渐扩大，表明 FA 不是导致两框架训练结果不一致的唯一因素，仍存在其他计算或参数更新差异。

### step7：继续查看 dump 数据差异

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/attention_score_diff_1.png)

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/attention_score_diff_2.png)

q、k 一致，attention_score 输出有小差异。

ms：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/attention_score_ms.png)

la：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/attention_score_la.png)

回到源码比对，发现 MindSpeed-LLM 和 LLaMA-Factory 的 attention_score 计算方式存在差异。

### step8：发现 mask 行为差异

ms：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/mask_behavior_ms_1.png)

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/mask_behavior_ms_2.png)

la：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/mask_behavior_la_1.png)

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/mask_behavior_la_2.png)

Attention mask 填充值存在差异（`-1e4` vs `-inf`）。MindSpeed-LLM 使用 `-1e4` 时，mask 值未充分小于实际 attention score 的最小值，导致 mask 位置未完全屏蔽，引入数值偏差。

### step9：实验：ms 关闭 FA，masked fill 改为 -inf；la 无修改

首 step loss 与 grad norm 均明显下降，更接近 LLaMA-Factory 的水平。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/mask_inf_fix_result_1.png)

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/mask_inf_fix_result_2.png)

关闭 FA，并将 MindSpeed-LLM 的 mask 填充值从 `-1e4` 修改为 `-inf` 后，Attention mask 行为与 LLaMA-Factory 对齐，降低了异常 mask 位置对 softmax 计算的影响，使首 step 梯度范数明显下降，更接近 LLaMA-Factory 的水平；说明 mask 填充值差异会影响 Attention 输出及梯度传播。但 loss 仍存在差异，表明除 mask 外仍有其他因素导致训练轨迹不一致。

### step10：同步 attn_weight 计算方式

同步 attn_weight 计算方式，使 LLaMA-Factory 与 MindSpeed-LLM 对齐。对齐后 Attention 模块的输入输出完全一致，下一步比对 MLP 模块。

### step11：比对 MLP 模块

训练规模单机八卡，DP8，有两张卡（1、7）的 loss 存在差异，其余卡 loss 完全对齐。

怀疑与不同序列长度有关：MindSpeed-LLM 框架 mlp 层输入 shape 在不同 rank 上不同（seq_len 不同），而 MLP 主要计算是 Linear（matmul），不同矩阵 shape 可能选择不同 matmul kernel，不同 kernel 可能产生不同累加顺序，因此怀疑 matmul 计算顺序。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/mlp_input_shape_diff.png)

开启环境变量 `export CLOSE_MATMUL_K_SHIFT=1`，启用 matmul 计算保序。第一步 loss 差异几乎可视为相同，前向计算输出 tensor 完全相同。

### step12：跑多步，继续实验

DP2PP4

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/dp2pp4_loss_gradnorm_1.png)

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/dp2pp4_loss_gradnorm_2.png)

loss 基本对齐，但 grad norm 差异仍旧较大，最终仍会导致长跑 loss 对不齐。

### step13：发现 ms 和 la 的 swiglu 实现不一致

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/swiglu_impl_diff.png)

### step14：修改 ms 矩阵为分割计算，与 la 保持一致

确认 MLP 层输出梯度不一致是由于矩阵分隔计算方式差异带来的：LLaMA-Factory 将矩阵分割计算后对 gate、up 输出的梯度求和，而 MindSpeed-LLM 直接做一次大的矩阵乘。同理推测 Attention 计算中也存在这种操作，于是将 MindSpeed-LLM 修改为分块乘再求和，使 MLP 层输出的梯度与 LLaMA-Factory 保持一致。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/split_matmul_gradnorm_result.png)

修改后 grad norm 误差明显下降。

### step15：对齐超参检查

MindSpeed-LLM 超参 `lr_decay_style` 为 `cosine`，LLaMA-Factory 超参 `lr_scheduler_type` 为 `cosine_with_min_lr`，需将学习率调度统一修改为 `constant`；两框架的 `train_iter` 超参不一致，需修改一致。这些差异都会影响学习率（lr），进而影响 loss。

减层到 4 层，单机单卡运行。同时 LLaMA-Factory 选用 ZeRO-0 策略，MindSpeed-LLM 选择 TP1/PP1/DP1 切分策略，对齐超参。发现 step1 embeddings 输入一致，输出有差别，注意到权重已经发生改变。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/embeddings_step1_diff_1.png)

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/embeddings_step1_diff_2.png)

查看 step0 优化器更新部分，LLaMA-Factory 使用的优化器为 adamW，MindSpeed-LLM 使用的优化器为 adam，但 LLaMA-Factory 的 weight_decay 设置的是 0，从优化器含义上来讲两者应该等价。

adam 优化器：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/adam_optimizer_formula.png)

adamW 优化器：

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/adamw_optimizer_formula.png)（与 Adam 相同）

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/adamw_weight_decay_formula.png)，其中 λ 是权重衰减系数 weight_decay。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/adamw_update_step_formula.png)

发现 adam 优化器的超参 `eps` 并未对齐：MindSpeed-LLM 是 `1e-06`，LLaMA-Factory 是 `1e-08`。将 MindSpeed-LLM 的 `eps` 调整为 `1e-8` 与 LLaMA-Factory 对齐后，进一步回溯 step0 的权重更新过程，发现梯度范数（grad norm）差异会影响梯度裁剪结果，从而导致参数更新不一致。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/gradnorm_diff_analysis.png)

为定位 grad norm 差异来源，对两框架 grad norm 计算过程进行分析，发现由于模型结构统计范围不同，MindSpeed-LLM 收集的 grad norm 数量与 LLaMA-Factory 不同；同时 qkv、gate+up 等大矩阵在 norm 计算过程中存在数值差异。进一步发现两框架 grad norm 的求和顺序不一致，可能引入浮点累加误差，因此尝试将 MindSpeed-LLM 的 grad norm 计算顺序调整为与 LLaMA-Factory 一致。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/gradnorm_order_adjusted.png)

调整后，单机单卡场景下前几个 step 的 loss 基本对齐，但后续 step 仍逐渐出现偏差，说明 grad norm 计算顺序差异并非唯一根因——虽然降低了初始参数更新差异，但仍存在其他累积性数值差异来源。

### step16：以上问题版本测试

对话改写类任务测试结果如下：

该版本与 LLaMA-Factory 的差距很小，满足要求。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/dialog_rewrite_eval_result.png)

分类任务的测试结果如下：

评分有所下降，经讨论认为属于正常现象。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/classification_eval_result.png)

### step17：优化器差异测试

此前已确定 MindSpeed-LLM 使用的优化器为 adam，LLaMA-Factory 使用的优化器为 adamW，weight_decay 设置为 0。现让 MindSpeed-LLM 向 LLaMA-Factory 对齐，loss 结果改善。

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/optimizer_aligned_loss_1.png)

![](../figures/cases/ascend_mindspeed_llm_llamafactory_loss_diff_localization/optimizer_aligned_loss_2.png)

## 问题根因

loss 差异来源及对应的解决思路如下。

前向：

- FA 融合算子与小算子实现差异；
- attention 小算子实现差异（`masked_fill`、`QK.T matmul` vs `baddbmm`）；
- matmul K-shift 导致部分 shape 下的累加序差异。

反向：

- swiglu 实现差异导致反向累加序差异。

优化器：

- qkv shape 不一致导致 grad norm 计算偏差：两边对齐 shape；
- `eps` 未对齐：两边对齐 eps；
- LLaMA-Factory 调用 `torch.optim.AdamW` 接口，MindSpeed-LLM 调用 `adam` 接口：两边对齐优化器类型和实现。

## 解决方案

- 前向：将 FA 融合算子拆分为小算子，与小算子实现对齐，对齐 attention、matmul 算子实现；
- 反向：对齐 swiglu 算子实现；
- 优化器：对齐 qkv shape、eps、优化器配置。

需要说明的是，不同框架间的实现存在差异属于正常现象。本文仅以框架间的差异定位作为例子，介绍问题定位方法。

