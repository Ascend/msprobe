# 昇腾 vLLM-Ascend PD 分离精度异常：根因定位与修复方案

本文档介绍昇腾vLLM-Ascend PD分离异构部署场景下的推理精度异常根因定位与修复，涵盖问题现象与环境、数据分级比对、QuaRot旋转量化根因分析及最终修复方案，适用于需要排查同类异构PD分离精度异常的用户。

## 1. 背景概述

在基于 vLLM-Ascend 进行 Prefill-Decode（PD）分离的异构部署场景中，通常采用不同算力特性的节点分别承担 Prefill 和 Decode 任务，以优化资源利用率。近期在部署 M2.5 大模型时，遇到了一种特殊的精度异常现象：PD 分离架构下，单请求（Single Curl）推理输出出现乱码，而在单节点混部或单节点独立运行场景下，输出均正常且一致。

本文记录了该问题的排查过程，深入分析昇腾 NPU 与异构处理器在异构计算及特定量化策略下的数值差异根因，并给出相应的解决方案，为类似异构 PD 分离场景提供技术参考。

## 2. 问题现象与环境

### 2.1 环境配置

* **框架版本**：vLLM 0.20.2
* **部署架构**：PD 分离异构部署
  * **P 节点（Prefill）**：昇腾 NPU（Ascend 950），TP4，EP4
  * **D 节点（Decode）**：昇腾 NPU（Ascend 950），TP4，EP4
* **量化策略**：
  * 昇腾 NPU 端：MXFP8 量化（采用 QuaRot 旋转量化）
  * 异构处理器端：FP8 量化
* **模型**：M2.5 模型

### 2.2 故障表现

* **异常场景**：PD 分离模式下，单请求推理输出乱码，精度严重受损。
* **正常场景**：
  * 单 P 节点独立运行：输出正常。
  * 单 D 节点独立运行：输出正常。
  * P/D 节点输出结果在独立运行时保持一致。

## 3. 排查与分析过程

### 3.1 初步验证：排除数据传输问题

首先怀疑 KV Cache 在 P 节点与 D 节点间传输过程中出现数据损坏或截断。通过手动采集 KV Cache 数据进行比对：

1. 对比 P 节点发送与 D 节点接收的 KV Cache 数据，确认一致。
2. 对比昇腾 NPU 在混部模式与 PD 分离模式下计算得到的 KV Cache，确认一致。

**结论**：数据传输链路正常，问题根源在于 P 节点（昇腾 NPU）与 D 节点（异构处理器）在计算过程中产生的数值差异，且该差异在 Decode 阶段被放大。

### 3.2 数据采集与分级比对

为了定位差异产生的具体层级，采集了 PD 混部场景下昇腾 NPU 和异构处理器的 Module 输入、输出、权重等统计值数据（包括 Tensor 的最大值、最小值、均值和 L2 范数）。

#### 疑点1：Embedding 层权重差异巨大

在比对中发现，Embedding 层的权重存在显著差异。

![Embedding层权重比对图：昇腾NPU与异构处理器权重数值差异显著，dtype均为bfloat16](../figures/cases/ascend_vllm_pd_disaggregation_precision_anomaly/embedding_weight_diff.png)

* **现象**：Embedding 层权重不一致，导致 `hidden_states` 输入后续 Layer 时即产生偏差。

![hidden_states输入比对图：Embedding权重不一致使输入后续Layer时即产生偏差](../figures/cases/ascend_vllm_pd_disaggregation_precision_anomaly/hidden_states_diff.png)

* **疑问**：Embedding 权重 dtype 均为 `bfloat16`，理论上未经过量化，为何会出现差异？
* **堆栈信息**：

```python
File /.../site-packages/vllm/model_executor/models/m2_model.py, line 358, in embed_input_ids
    return self.embed_tokens(input_ids)
File /.../site-packages/vllm/model_executor/models/m2_model.py, line 371, in forward
    hidden_states = self.embed_input_ids(input_ids)
```

* **推导**：最终 Logits 层的差异却较小，这与混部场景下首 Token 一致的现象相符，后续层可能存在某种“收敛”或“抵消”机制。

![最终Logits层比对图：昇腾NPU与异构处理器输出差异较小，后续层存在收敛抵消](../figures/cases/ascend_vllm_pd_disaggregation_precision_anomaly/final_logits_diff.png)

#### 疑点2：Attention 层中 Q/K 一致，但 V 差异显著

进一步分析 Attention 层的输入 Q、K、V：

![Attention层Q、K、V比对图：Q和K数值基本一致而V差异巨大](../figures/cases/ascend_vllm_pd_disaggregation_precision_anomaly/attention_qkv_diff.png)

* **现象**：Q 和 K 的值在昇腾 NPU 和异构处理器上基本一致，但 V 的值差异巨大。
* **推导**：Q、K、V 均由权重线性变换得到。既然 Q/K 一致，说明对应的权重变换在两种硬件上表现一致；而 V 的差异暗示 V 对应的权重处理逻辑存在特殊之处。

## 4. 根因分析：QuaRot 旋转量化的影响

通过检查昇腾 NPU 端的量化配置，发现其启用了 **QuaRot（Quantization with Rotation）** 技术。QuaRot 的核心思想是对权重和激活值施加正交旋转（Hadamard 变换），以消除 Outlier，提高低精度量化的准确性。

### 4.1 为什么 Embedding 层权重差异大？

* **昇腾 NPU 端**：存储的 Embedding 权重已经过旋转处理，即 $W_{emb}' = W_{emb} @ H$（$H$ 为 Hadamard 矩阵）。
* **异构处理器端**：未应用旋转操作，存储的是原始权重 $W_{emb}$。
* **结果**：昇腾 NPU 输出的 `hidden_states` 是旋转后的向量，而异构处理器是原始向量。这解释了为何从第一层开始，输入数据就存在系统性差异。

### 4.2 为什么最终 Logits 几乎一致？

QuaRot 的设计是完全可逆的。虽然中间层输入不同，但通过后续层的权重吸收和旋转抵消，最终输出能够回归到一致的空间。

### 4.3 为什么 Q/K 一致，而 V 差异大？

这是理解 PD 分离精度问题的关键。在计算 Q、K、V 时：

1. **Q 和 K 的旋转抵消**：
   * 输入数据已被旋转（$XQ$）。
   * 权重 $W_Q$ 和 $W_K$ 在量化过程中吸收了旋转矩阵 $Q$ 的转置（$W_{Q\_fused} = H_{full} @ ... @ W_Q$）。
   * 计算时，旋转矩阵相互抵消，使得昇腾 NPU 和异构处理器输出的 Q 和 K 不带旋转信息，因此两者基本一致。
2. **V 的特殊处理**：
   * 权重 $W_V$ 额外吸收了一个分块旋转矩阵 $H_{head}$（代码中称为 `rot_uv` 或 $H_{block\_shifted}$）。
   * 由于输入数据的旋转与 $W_V$ 中的旋转矩阵不完全匹配（或设计意图不同），导致昇腾 NPU 计算出的 V 与异构处理器不同。

**图示逻辑**：

![QuaRot旋转矩阵作用示意图：Q、K旋转相互抵消输出一致，V额外吸收H_head矩阵输出不一致](../figures/cases/ascend_vllm_pd_disaggregation_precision_anomaly/quarot_rotation_diagram.png)

* $Q, K$：旋转抵消 → 输出一致。
* $V$：额外吸收 $H_{head}$ → 输出不一致。

### 4.4 为什么 V 的差异会导致 Decode 乱码？

* **Q/K 的作用**：主要用于计算 Attention Score（$Q @ K^T$）。Softmax 对 Score 的绝对值不敏感，只要排序关系不变，Attention 输出就不会显著变化。因此，Q/K 的一致保证了 Attention 机制的基础稳定性。
* **V 的作用**：Attention 输出直接由 $Score @ V$ 得到。V 的误差会直接传递到 Attention 输出，进而影响后续 MLP 层的计算。
* **异构差异放大**：在 PD 分离场景中，P 节点（昇腾 NPU）生成的 KV Cache 中的 V 部分包含了昇腾 NPU 特有的旋转信息。当 D 节点（异构处理器）接收并解码时，它使用的是未经过相应旋转处理的权重逻辑，导致对 V 的解读出现偏差。这种偏差在逐 Token 生成的过程中不断累积，最终导致输出乱码。

## 5. 解决方案

### 5.1 验证方案

重新量化了一版权重，禁用 QuaRot 旋转量化。在 PD 分离单请求测试中，精度恢复正常。这证实了 QuaRot 旋转矩阵在异构节点间的兼容性问题是导致乱码的根本原因。

### 5.2 最终修复方案

**去除 $W_V$ 额外吸收的 $H_{head}$ 矩阵。**

通过调整量化配置，确保 $W_V$ 不再吸收额外的分块旋转矩阵，从而保证昇腾 NPU 和异构处理器在计算 V 时的一致性，消除异构部署下的数值差异。

## 6. 附录：QuaRot 旋转矩阵详解

### 6.1 全局旋转矩阵 $H_{full}$（代码中常记为 $Q$）

* **维度**：$hidden\_dim \times hidden\_dim$（如4096×4096）。
* **性质**：归一化 Hadamard 矩阵，正交对称（$H_{full}^T = H_{full}$，$H_{full} @ H_{full} = I$）。
* **作用**：将数值分布“打散”，消除 Outlier，提高量化精度。
* **吸收机制**：通过 LayerNorm-Linear Fusion，$H_{full}$ 被吸收进 $W_Q$ 和 $W_K$（$W_{Q\_fused} = H_{full} @ diag(\gamma) @ W_Q$）。由于输入数据也经过 $H_{full}$ 旋转，两者在计算 Q/K 时相互抵消。

### 6.2 分块旋转矩阵 $H_{block\_shifted}$（代码中常记为 $H_{head}$ 或 `rot_uv`）

* **维度**：分块对角矩阵，每个 Block 大小为 $head\_dim \times head\_dim$（如128×128），共 $num\_heads$ 个 Block。
* **区别**：与 $H_{full}$ 的全局旋转不同，$H_{block}$ 是每个 Head 独立的局部旋转。
* **Shifted 含义**：在标准 Hadamard 基础上进行了移位（排列）操作，用于适配 V 和 Output 之间的对齐。
* **吸收机制**：直接吸收进 $W_V$ 和 $W_O$。

### 6.3 为什么仅 V 需要 $H_{block\_shifted}$？

* **Q/K 的鲁棒性**：Q 和 K 仅用于计算 Attention Score。即使存在量化误差，只要 Score 的相对排序不变，Attention 机制就能保持相对稳定。$H_{full}$ 已足以保证 Q/K 的量化质量。
* **V 的敏感性**：V 的误差会直接线性传递到 Attention 输出（$attn\_out = score @ V$）。此外，Head 内部常存在局部 Outlier，全局的 $H_{full}$ 无法精细调整 Head 内部的结构，因此需要 $H_{block}$ 进行局部优化。但在异构 PD 分离场景下，这种局部优化导致了昇腾 NPU 和异构处理器计算结果的不一致，需根据实际部署情况权衡是否启用。

