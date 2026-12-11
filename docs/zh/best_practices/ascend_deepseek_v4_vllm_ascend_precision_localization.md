# DeepSeek-V4 在昇腾 vLLM-Ascend 的精度问题定位与解决实践

## 背景概述

随着 DeepSeek-V4 系列模型在昇腾平台上的适配推进，我们针对不同的模型规格（Flash 与 Pro）及多款昇腾硬件加速平台进行了多版本的 vLLM 适配方案验证。在适配过程中，我们遇到了两类典型的推理精度异常问题：一是 Flash 模型在特定模式下出现长文本复读及截断现象；二是 Pro 模型在推理时返回空响应。本文旨在梳理这两类问题的排查过程、根因分析及最终解决方案，总结"人工指引 + AI 自主调试"的高效定位方法论，为后续类似场景下的精度问题排查提供参考。

## 问题现象

### Flash 模型：长文本复读与截断

在 gpqa 数据集评测中，DeepSeek-V4-Flash 模型评分偏低。通过 Bad Case 分析发现，异常表现为回复至中后段时出现大量重复内容，直至被截断。

- **复现条件**：
  
  - 开启 Think 模式时必现，关闭 Think 模式后问题消失。
  - 在 `aclgraph` 模式下，通常第 6 次请求复现；在 `eager` 模式下，第 1 次请求即可复现。
- **Bad Case 示例**：
  输入为一道关于量子力学角动量耦合的概率计算题。模型在推理过程中，前半部分逻辑正确，但在后续步骤中陷入死循环，反复输出相同的 Clebsch-Gordan 系数推导片段，最终导致输出截断。
  
  **正常响应片段**：
  
  ```text
  ... Therefore, the probability of finding both m1=-1 and m2=-1 should be zero because the total m is -1... So answer should be B) 0.
  ```
  
  **异常响应片段（复读至截断）**：
  
  ```text
  ... Also ( -1,0) and (0,-1) are the only ones? Also (1,-2) not possible because m2 max is 1. Also ( -1,0) and (0,-1) are the only ones? Also ( -1,0) and (0,-1). Also ( -1,0) and (0,-1). Also ( -1,0) and (0,-1). Also ( -1,0) and (0,-1). ...
  ```

### Pro 模型：空响应

DeepSeek-V4-Pro 模型在推理任意问题（如"你是谁"）时，均返回空字符串，无法生成有效内容。

## 定位与解决过程

### Flash 模型复读问题分析

针对 Flash 模型的复读问题，我们引入了 AI 自主调试工具进行辅助定位。

#### 初步尝试与方案评估

AI 首先给出了两版解决方案：

1. **方案一**：放弃 Shared KV Cache 优化。该方案虽能消除复读现象，但会导致显存占用显著增加，影响推理性能，故不予采纳。
2. **方案二**：深入底层算子分析。

#### 根因定位

通过研读代码及日志分析，发现问题的本质在于长序列场景下，`npu_scatter_nd_update_v2` 算子存在线性地址精度丢失的风险。当物理地址 Stride 较大时，算子误入了 FP32 Sort Path，导致地址计算精度不足，进而引发 KV Cache 写入错误，最终导致模型生成逻辑混乱和复读。

#### 解决方案

通过修复 `npu_scatter_nd_update_v2` 算子的地址计算逻辑，解决了精度丢失问题。该修复方案不影响模型性能，且彻底消除了复读现象。

**注意**：该问题在 vLLM Ascend v0.20.2rc1 版本上修复。

**调试 Skill 示例**：

为了标准化此类问题的排查流程，我们沉淀了以下 Skill，用于自动化诊断和修复 vLLM/vLLM-Ascend 的推理精度问题：

```markdown
---
name: vllm-ascend-fix
description: 修复vLLM/vLLM-Ascend推理精度问题
---

## 概述
本skill用于诊断和修复vLLM及vLLM-Ascend框架下大模型推理精度异常问题。

## 工作流程

### 步骤1：拉起服务
...
### 步骤2：执行测试用例
...
### 步骤3：验证结果并修复问题
...
```

### Pro 模型空响应问题分析

Pro 模型的空响应问题排查过程如下：

#### KV Cache 分组问题

首先发现 Pro 模型的 KV Cache 分组逻辑存在缺陷。修复分组问题后，模型仍能生成内容，但问题依旧存在。

#### 算子级调试

通过手动在 KV Cache 压缩算子（compressor）前后插入打点日志，发现执行完 compressor 算子后，`compressor_attn_cache` 中出现 NaN 值。

![compressor 算子前后打点日志截图，执行后 compressor_attn_cache 中出现 NaN 值](../figures/cases/ascend_deepseek_v4_vllm_ascend_precision_localization/compressor_nan_debug_log.png)

![compressor_kv_state 与 compressor_score_state 张量数据截图，每个 token 最后一列出现极大/极小值](../figures/cases/ascend_deepseek_v4_vllm_ascend_precision_localization/compressor_tensor_extreme_values.png)

#### 根因定位

进一步保存 Tensor 数据进行分析，发现 `compressor_kv_state` 和 `compressor_score_state` 在算子执行后，每个 token 对应数据的最后一列出现了极大/极小值。由于 `compressor_attn_cache` 是由上述状态 Cast 到 FP8 得到的，因此包含了 NaN。

将这一现象及算子代码输入给 AI 进行辅助分析，最终定位到 **compressor 算子的优化模板存在内存越界问题**，导致数据写入异常。

#### 解决方案

修复 compressor 算子的内存越界问题后，Pro 模型推理恢复正常。

**注意**：该问题在 vLLM Ascend v0.20.2rc1 版本上修复。

## 问题根因总结

1. **Flash 模型复读问题**：`npu_scatter_nd_update_v2` 算子在高 Strided Physical Address 下误走 FP32 Sort Path，导致线性地址精度丢失，进而引发 KV Cache 数据错误。
2. **Pro 模型空响应问题**：Compressor 算子的优化模板存在内存越界，导致 KV Cache 压缩过程中产生 NaN，进而导致推理中断。

## 经验总结

本次问题的排查过程验证了"人工指引方向 + AI 自主调试"的高效定位模式：

1. **人工聚焦**：人工经验用于缩小问题范围、设定排查方向（如区分模型版本、关注特定算子），避免 AI 定位过于发散，确保结论的可信度。
2. **AI 全局分析**：AI 具备强大的代码阅读和日志分析能力，能够快速遍历全局代码，发现人工容易忽略的细节（如算子内部的内存越界或精度路径选择）。
3. **协同效应**：两者紧密配合，显著提升了定位效率。没有人工聚焦，AI 可能陷入无效搜索；没有 AI 辅助，人工可能受限于认知盲区，效率低下。

通过建立标准化的调试 Skill 和沉淀此类问题的排查经验，我们能够有效应对未来 vLLM-Ascend 适配中可能出现的各类精度与性能挑战。

