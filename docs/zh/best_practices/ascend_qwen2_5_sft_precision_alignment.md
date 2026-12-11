# 昇腾 NPU 上 Qwen2.5 全参微调精度对齐：从数据预处理到 Pack 模式优化

本文档介绍昇腾NPU上Qwen2.5系列模型全参微调的精度对齐方法，涵盖数据预处理对齐、Linear层精度差异处理、多轮对话Mask逻辑修正与Pack模式序列打包优化，适用于在MindSpeed-LLM与LLaMA-Factory之间排查跨平台精度差异的开发者。

## 1. 背景概述

在基于 MindSpeed-LLM（昇腾 NPU）与 LLaMA-Factory（业界参考框架）进行 Qwen2.5 系列模型全参微调（SFT）的过程中，开发者常面临跨平台精度对齐的挑战。特别是在 BF16 精度下，由于底层算子实现、数据处理逻辑及分布式训练策略的差异，往往会出现 Loss 曲线不一致、多轮对话填充异常以及 Pack 模式下训练震荡等问题。

本文以 Qwen2.5-7B 模型为例，详细记录从单卡单层调试到多卡分布式训练的全链路精度对齐过程，涵盖数据预处理对齐、Linear 层精度差异处理、多轮对话 Mask 逻辑修正以及 Pack 模式下的序列对齐优化，旨在为开发者提供一套可复用的精度对齐排查思路与解决方案。

## 2. 问题现象

在初始测试阶段，使用 `alpaca_en_demo` 数据集进行全参微调，发现以下核心问题：

1. **Loss 曲线不一致**：LLaMA-Factory 与 MindSpeed-LLM 的 Loss 曲线存在显著差异，且随着训练步数增加，误差逐渐扩大。
2. **多轮对话异常**：在单轮对话场景下精度基本对齐，但在多轮对话场景中，昇腾 NPU 侧出现异常的填充值（-100），导致输入数据逻辑错误。
3. **Pack 模式震荡**：开启 Pack 模式后，Loss 曲线出现周期性尖刺，且整体相对误差较大，难以收敛。

![LLaMA-Factory与MindSpeed-LLM全参微调Loss曲线对比，昇腾NPU侧Loss偏高，误差随训练步数扩大](../figures/cases/ascend_qwen2_5_sft_precision_alignment/loss_curve_diff.png)

## 3. 排查与解决过程

### 3.1 数据预处理对齐：消除输入差异

**现象分析**

缩小场景至单卡单层，关闭 Shuffle 后对比 Loss，发现即使只有一条数据，初始 Loss 也存在差异。通过打印 Attention Mask 和 Labels，发现昇腾 NPU 侧的 Labels 序列与参考框架侧存在一位差异。

![昇腾NPU侧与参考框架侧单条数据的Attention Mask与Labels打印对比第一组，逐位置比对发现Labels错位一位](../figures/cases/ascend_qwen2_5_sft_precision_alignment/labels_mask_diff_1.png)
![昇腾NPU侧与参考框架侧同一数据打印对比第二组，用于确认Labels序列与参考框架错位一位的具体位置](../figures/cases/ascend_qwen2_5_sft_precision_alignment/labels_mask_diff_2.png)

**定位与解决**

1. **检查预处理参数**：定位到昇腾 NPU 侧 ModelLink 微调数据预处理时，默认开启了 `--append-eod` 参数，而参考框架侧未开启。该参数导致 EOS Token 处理逻辑不一致。
   * **操作**：在预训练指令中移除 `--append-eod` 参数。
2. **验证单条数据**：重新运行单条数据测试，Input IDs 和 Labels 完全一致。
3. **多条数据验证**：测试四条数据构成的输入，发现参考框架侧 LLaMA-Factory 设置了 `overwrite_cache: true` 且保存 `data.json` 时带有 Rank 后缀，确保缓存不冲突。经确认，数据预处理阶段已对齐。

### 3.2 非 Pack 模式：Linear 层精度差异处理

**现象分析**

数据对齐后，非 Pack 模式下 Qwen2.5-7B BF16 场景仍存在精度偏差。历史经验表明，BF16 在处理大数值矩阵乘法时可能存在精度损失，通常 LLaMA-Factory 会将 Linear 层权重和 Bias 转换为 FP32 进行计算以提升精度。

**定位与解决**

1. **对比算子实现**：通过工具扫描配置差异，发现昇腾 NPU 侧使用 `matmul + bias` 算子，而参考框架侧 LLaMA-Factory 默认对 Linear 层进行 FP32 升精度处理。
2. **实验验证**：
   * 尝试将参考框架侧 Linear 替换为等价的 `matmul + bias`，Loss 误差明显缩小，但未完全对齐。
   * 关闭 LLaMA-Factory 的 FP32 升精度功能后，单轮对话训练完全对齐。
3. **根因确认**：参考框架侧 LLaMA-Factory 默认将 Linear 层转为 FP32 计算，而昇腾 NPU 侧保持 BF16 精度，两者在数值精度上不等价。
4. **最终方案**：为满足 BF16 精度对齐诉求，关闭参考框架侧 LLaMA-Factory 的 FP32 升精度功能，确保两侧均在 BF16 精度下运行。

**多轮对话 Mask 逻辑修正**

在非 Pack 模式对齐后，多轮对话训练出现昇腾 NPU 侧异常填充 -100 的问题。

* **根因**：多轮对话需拼接历史数据与当前数据，昇腾 NPU 侧代码实现中对当前数据的 Mask 处理逻辑存在偏差。
* **解决**：修正昇腾 NPU 侧代码逻辑，确保拼接后的序列 Mask 正确，多轮对话训练随之对齐。

### 3.3 Pack 模式对齐：序列处理与 Epoch 边界优化

**现象分析**

开启 Pack 模式后，8 卡单层与单卡 4 层 Loss 曲线对不齐。

![开启Pack模式后8卡单层与单卡4层训练的Loss曲线对比，两侧曲线走势不一致，难以对齐](../figures/cases/ascend_qwen2_5_sft_precision_alignment/pack_mode_loss_misalign.png)

且每隔一个 Epoch 出现 Loss 尖刺。

![Pack模式训练Loss曲线中每隔一个Epoch出现的周期性尖刺，尖刺位置对应Epoch结束边界](../figures/cases/ascend_qwen2_5_sft_precision_alignment/epoch_loss_spike.png)

#### 3.3.1 注意力机制与输入对齐

* **初步尝试**：开启 `square_alibi_mask` 配置以增强关键 Token 关注，Loss 曲线有所好转，但未根本解决。
* **深入分析**：通过模型分级可视化工具（MindSpeed-LLM 与 LLaMA-Factory 对比），发现首个隐藏层输入一致，但输出存在差异。进一步定位到 Pack 模式下 Token 和 Labels 的输入存在细微差异。
* **解决**：调整输入处理逻辑，确保 Pack 模式下两侧框架的 Token 和 Label 输入完全一致。

#### 3.3.2 Epoch 边界 Loss 尖刺问题

* **现象**：Loss 曲线每隔几十个 Step 出现尖刺，对应 Epoch 结束位置。
* **根因**：当数据集大小无法被 Global Batch Size (GBS) 整除时，MindSpeed-LLM 与 LLaMA-Factory 在 Epoch 结束时的数据处理策略（如 Drop Last 或 Padding）存在差异，导致下一个 Epoch 初始步的 Loss 无法对齐。
* **解决**：
  1. **数据截断**：将数据集大小截断为可被 GBS 整除的数值（如从 45 截断为 40），尖刺现象明显改善。
  2. **配置优化**：引入 `--padded-samples` 参数或调整数据加载逻辑，确保 Epoch 切换时的数据一致性。

#### 3.3.3 分布式切分策略与 NEAT-PACK 优化

* **挑战**：即使数据对齐，多轮对话长序列（GBS 8）训练仍存在明显相对误差。
* **排查**：
  1. **工具版本适配**：初期精度采集工具报错，经定位确认为 CANN 包版本与采集工具的适配问题，升级工具后成功采集到 Mix 级别精度数据。
  2. **切分策略差异**：昇腾 NPU 侧采用 PP4、TP2 切分，参考框架侧切分策略未知，导致 Layer 结构映射不一致（昇腾 NPU 侧 Layer 不连续）。
  3. **核心优化**：
     * **启用 NEAT-PACK**：在 MindSpeed-LLM 中添加 `--neat-pack` 参数，代码层面新增分支处理，优化 Pack 场景下的序列打包逻辑。
     * **切换 FA 算子**：将非 FA 算子替换为 Flash Attention (FA) 算子，提升计算效率与精度稳定性。

**最终结果**

经过上述优化，Loss 曲线明显下降并趋于稳定。对比参考框架与昇腾 NPU 的 Loss 曲线，两者高度重合，精度对齐达标。

![优化后参考框架与昇腾NPU的Loss曲线对比，两条曲线高度重合且Loss明显下降并趋于稳定](../figures/cases/ascend_qwen2_5_sft_precision_alignment/final_aligned_loss_curves.png)

## 4. 总结与建议

在跨平台（昇腾 NPU 与业界参考框架）进行 LLM 全参微调时，精度对齐需重点关注以下三个层面：

1. **数据预处理一致性**：
   
   * 检查 EOS/Pad Token 处理逻辑（如 `append-eod` 参数）。
   * 确保 Labels 和 Attention Mask 的生成逻辑在两侧框架中完全等价。
   * 注意 `overwrite_cache` 及数据分片策略，避免缓存污染或 Rank 混淆。
2. **算子精度与实现差异**：
   
   * 关注 Linear 层是否默认进行 FP32 升精度处理。若需 BF16 对齐，需统一两侧框架的精度策略。
   * 多轮对话场景下，仔细检查历史数据拼接后的 Mask 逻辑，避免错误 Mask 导致的有效数据丢失。
3. **分布式训练与 Pack 模式优化**：
   
   * **Epoch 边界处理**：确保数据集大小能被 GBS 整除，或统一两侧框架在 Epoch 结束时的 Padding/Drop Last 策略。
   * **序列打包优化**：在 Pack 模式下，推荐使用 `--neat-pack` 等优化参数，并结合 Flash Attention 算子，以解决长序列下的精度误差和训练震荡问题。
   * **切分策略对齐**：在分布式训练中，尽量保持两侧框架的并行切分策略（PP/TP）一致，或通过配置映射关系确保模型结构的可比性。

通过系统性地排查数据、算子及分布式策略，可以有效实现 MindSpeed-LLM 与业界主流框架的精度对齐，保障模型迁移与部署的稳定性。

