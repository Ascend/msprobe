# SDXL模型迁移昇腾NPU训练Loss为NaN：Flash Attention Scale参数对齐实践

本文档介绍SDXL模型迁移至昇腾NPU平台训练时Loss出现NaN问题的定位过程，通过数据Dump、跨设备比对与算子参数对齐确认根因为Flash Attention的Scale参数默认值不一致，适用于进行Attention类算子跨平台迁移的开发者。

## 背景概述

在将基于 PyTorch 的 Stable Diffusion XL（SDXL）模型迁移至昇腾 NPU 平台进行微调训练时，遇到训练初期 Loss 发散为 NaN 的问题。该问题仅在启用 Flash Attention 算子时出现，具有典型的跨平台算子行为差异特征，且与算子默认 Scale 参数设置密切相关。本文记录了通过数据 Dump、跨设备比对与算子参数对齐分析定位根因的过程，为类似迁移场景提供参考。

## 问题现象描述

- **训练阶段**：模型在第 0 步前向传播正常，但在反向传播计算梯度时，`latents` 的梯度出现 NaN。
- **异常位置**：调用栈显示，NaN 出现在 `pipeline_stable_diffusion_xl.py` 的 `prepare_latents` 阶段，具体操作为 `latents = latents * self.scheduler.init_noise_sigma`。由于输入 `latents` 包含 NaN，导致乘法结果溢出。
- **对比现象**：
  - **其他平台端**：使用 Flash Attention 2.7.4 版本，训练稳定，Loss 收敛正常。
  - **NPU 端**：使用 `npu_fusion_attention` 算子，启用 Flash Attention 模式，第 0 步反向传播后梯度即出现 NaN。
  - **NPU 端（禁用 FA）**：关闭 Flash Attention，使用标准 Attention 实现，训练正常，无 NaN 产生。

## 故障排查

### 1. 数据采集与初步定位

使用 `msprobe` 工具采集 NPU 端的 L1 级别数据，以精确定位 NaN 产生的具体算子及调用栈。

- **NaN 出现位置**：采集数据显示，第一个出现 NaN 的位置位于 `prepare_latents` 函数中。
- **梯度分析**：打印 `latents` 的梯度发现，第 0 步反向传播结束后，梯度已变为 NaN。这表明问题并非发生在第 1 步的前向计算中，而是第 0 步的反向传播过程中产生了数值溢出（FP16 精度下）。
- **调用栈确认**：
  
  ```python
  File .../site-packages/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py, line 726, in prepare_latents, 
  latents = latents * self.scheduler.init_noise_sigma
  ```
  
  此时 `latents` 由外部传入，`requires_grad=True`，其内部已包含 NaN 值。

### 2. 算子替换与隔离测试

为了验证是否为 Flash Attention 算子导致的问题，进行了以下对比测试：

- **测试 A：禁用 Flash Attention**
  
  在 NPU 64G 环境下，禁用 Flash Attention，使用标准 Attention 实现。结果显示训练正常，Loss 无 NaN。这初步排除了模型结构或数据预处理的问题，将嫌疑指向了 FA 算子。
- **测试 B：替换 FA 算子实现**
  
  尝试将其他平台的 `flash_attn_func`（v2.7.4）替换为 NPU 端的 `npu_fusion_attention`，并设置 `sparse_mode=3` 以模拟稀疏计算。
  
  ```python
  # 修改后的代码
  attn_output = npu_fusion_attention(query_states, key_states, value_states, head_num, "BSND",
                                     keep_prob=1.0, scale=self.scale)[0]
  ```
  
  替换后，NaN 问题依然存在，且结果与原始 FA 实现一致，进一步确认问题根源在于 `npu_fusion_attention` 算子的参数配置差异。

### 3. 跨设备数据比对

为了深入分析算子差异，将其他平台端 FA 算子的输入输出数据 Dump 下来，并在 NPU 上重新计算进行比对。重点检查了两个关键模块：`CLIPAttentionFA2` 和 `Phi3FlashAttention2`。

#### 3.1 CLIPAttentionFA2 比对

- **原始代码**：
  
  ```python
  attn_output = flash_attn_func(
      query_states,
      key_states,
      value_states,
      dropout_p=self.dropout if self.training else 0.0,
      softmax_scale=self.scale,
      causal=False,
  ).reshape(bsz, tgt_len, embed_dim)
  ```
- **NPU 迁移代码**：
  
  ```python
  head_num = query_states.shape[2]
  attn_output = npu_fusion_attention(query_states, key_states, value_states, head_num, "BSND",
                                     keep_prob=1.0, scale=self.scale)[0]
  attn_output = attn_output.reshape(bsz, tgt_len, embed_dim)
  ```
- **比对结果**：在默认参数下，NPU 输出与原实现输出存在显著差异，且 NPU 端数据出现溢出迹象。

#### 3.2 Phi3FlashAttention2 比对

- **原始代码**：
  
  ```python
  attn_output = flash_attn_func(
      query_states,
      key_states,
      value_states,
      dropout,
      softmax_scale=softmax_scale,
      causal=causal,
  )
  ```
- **NPU 迁移代码**：
  
  ```python
  device = torch.device('npu')
  atten_mask_npu = torch.from_numpy(np.triu(np.ones([2048, 2048]), k=1)).bool().to(device)
  head_num = query_states.shape[2]
  attn_output = npu_fusion_attention(query_states, key_states, value_states, head_num, "BSND", keep_prob=1.0, atten_mask=atten_mask_npu, sparse_mode=3)[0]
  ```
- **比对结果**：同样发现输出结果不一致，且 NPU 端数值范围异常。

### 4. 根因定位：Scale 参数不一致

通过深入分析 `flash_attn_func` 和 `npu_fusion_attention` 的文档及默认行为，发现关键差异在于 **Softmax Scale** 的处理：

- **其他平台端（`flash_attn`）**：当 `softmax_scale` 为 `None` 时，默认值为 $1/\sqrt{d_k}$（其中 $d_k$ 为 head 维度）。
- **NPU 端（`npu_fusion_attention`）**：当 `scale` 参数未显式传入或为默认值时，其内部默认值为 `1.0`。

在 SDXL 模型中，`self.scale` 通常由 `head_num` 推导得出，但在某些迁移场景下，若未显式传递计算后的 scale 值，NPU 算子将使用 `1.0` 作为缩放因子，而其他平台算子使用 $1/\sqrt{d_k}$。由于 $1/\sqrt{d_k}$ 远小于 1.0（例如 $d_k=64$ 时，$1/\sqrt{64}=0.125$），NPU 端较大的 Scale 值会导致 Softmax 前的 Logits 数值过大，在 FP16 精度下极易发生上溢（Overflow），进而导致 NaN。

**验证与修复**：

显式计算并传入正确的 Scale 值：

```python
scale = 1.0 / math.sqrt(query_states.shape[-1])
attn_output = npu_fusion_attention(..., scale=scale)[0]
```

修复后，重新运行训练，整网 Loss 正常收敛，不再出现 NaN。

## 问题根因

Flash Attention 算子在跨平台迁移中，需关注 **默认 Scale 参数不一致** 的情况：

1. **其他平台（`flash_attn`）**：默认 Scale 为 $1/\sqrt{d_k}$，符合 Transformer 标准实现。
2. **NPU（`npu_fusion_attention`）**：默认 Scale 为 `1.0`。

在模型迁移过程中，若未显式对齐 Scale 参数，NPU 端会使用较大的默认值 `1.0`，导致 Attention 机制中的数值计算在 FP16 精度下溢出，产生 NaN。

## 解决方案

在进行 Flash Attention 算子跨平台迁移时，务必显式指定 `scale` 参数，确保与基准实现行为一致。

**推荐做法：**

1. **显式计算 Scale**：在调用 `npu_fusion_attention` 前，根据 Query 的 Head 维度计算 Scale：
   
   ```python
   import math
   # 假设 query_states 的 shape 为 [batch, seq_len, num_heads, head_dim]
   head_dim = query_states.shape[-1]
   scale = 1.0 / math.sqrt(head_dim)
   
   attn_output = npu_fusion_attention(
       query_states, 
       key_states, 
       value_states, 
       head_num, 
       "BSND",
       keep_prob=1.0, 
       scale=scale  # 显式传入计算后的 scale
   )[0]
   ```
2. **参数对齐检查**：在迁移任何使用 Attention 机制的模型时，建议检查 Attention 模块中 `softmax_scale` 或 `scale` 参数的传递逻辑，确保跨平台实现的一致性。
3. **精度监控**：在 FP16 训练初期，建议启用梯度监控或定期 Dump 关键算子（如 Attention、LayerNorm）的输出，以便在数值溢出初期及时发现并定位问题。

