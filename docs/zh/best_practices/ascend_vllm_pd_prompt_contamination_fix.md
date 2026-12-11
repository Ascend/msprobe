# vLLM-Ascend PD 分离多并发 Prompt 污染根因分析与修复实践

本文档介绍vLLM-Ascend PD分离多并发场景下的Prompt污染问题，涵盖现象复现、对比实验定界、Scheduler代码逻辑根因分析与new_token_ids动态下发的修复方案，适用于采用PD分离、PP并行与异步调度架构的大模型推理服务开发者。

## 背景概述

在基于 vLLM-Ascend 构建的大模型推理服务中，为提升长文本处理能力与系统吞吐量，我们采用 PD（Prefill/Decode）分离的异构量化部署架构。引入 PP并行与异步调度（Async Scheduling）后，系统在长文本理解数据集上精度显著下降，出现典型的"Prompt 污染"现象——模型回复中混杂其他并发请求的内容。该问题仅在 PD 分离 + PP 并行 + 多并发 + 异步调度的特定组合下复现。本文记录该问题的定位过程、根因分析与解决方案，为类似架构下的精度稳定性提供参考。

## 问题现象与初步排查

### 现象描述

在 PD 分离部署模式下，当并发请求数量增加且启用 PP 并行时，模型输出出现严重偏差。具体表现为生成的 Token 序列中包含了不属于当前请求的 Prompt 内容，即"答非所问"或"内容串扰"。

### 对比实验与定界

为缩小问题范围，我们进行了多维度的对比实验，结果如下表所示：

| 部署形态 | PP配置 (P节点) | TP配置 (P节点) | Prefix Cache | 并发模式 | 精度评测结果 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 异构分离 | 2 | 4 | 是 | 多并发 | **异常** |
| 同构混部 | 2 | 4 | 是 | 多并发 | 正常 |
| 同构分离 | 2 | 4 | 是 | 多并发 | **异常** |
| 同构分离 | 2 | 4 | 否 | 多并发 | **异常** |
| 同构分离 | 2 | 4 | 否 | 单并发 | 正常 |
| 同构分离 | 1 | 8 | 否 | 多并发 | 正常 |

**关键结论：**

1. **场景依赖**：问题仅出现在 **PD 分离** 场景，PD 混部时精度正常。
2. **并行策略依赖**：问题仅出现在 **PP 并行** 场景，纯 TP 并行时精度正常。
3. **并发模式依赖**：问题仅出现在 **多并发** 场景，单并发时精度正常。
4. **传输链路验证**：通过比对 P 节点 KV Connector 发送与 D 节点 KV Connector 接收的 KV Cache，确认 KV Cache 传输过程数据一致，排除通信链路数据损坏的可能。

## 定位过程

### 问题确认与复现

基于上述定界，我们将焦点锁定在 PD 分离架构下 PP 并行与异步调度交互的逻辑上。通过构造特定的长文本多并发请求，稳定复现了 Prompt 污染现象。

### 代码逻辑分析

结合 PP 并行和异步调度的配置信息，我们深入分析了 vLLM 社区版本的 Scheduler 逻辑，特别是 `chunked prefill`（分块预填充）的处理流程。

**原有逻辑的局限：**

在 PP 非异步模式下，Scheduler 会将本轮 Running Request 的 `new_token_ids` 带回 Worker 进行更新。而在 PP 异步模式下，原代码注释假设 token ids 会通过 `input_batch.prev_sampled_token_ids` 的 NPU Broadcast 机制传递，因此省略了显式的 `new_token_ids` 下发。

**假设的局限性：**

这一假设仅对 **Decode 阶段的上一轮采样 Token** 成立，但不适用于 **Chunked Prefill 阶段的下一段 Prompt Tokens**。

- `prev_sampled_token_ids` 的形状为 `[num_reqs, 1]`，仅包含上一轮采样出的 1 个 Token。
- Chunked Prefill 的第二个 Chunk 需要的是完整的一段 Prompt Token IDs。

### 根因推导

由于上述假设不成立，在 Async + PP 模式下，Scheduler 不再通过 `new_token_ids` 下发 Chunked Prefill 的 Token IDs，引发以下连锁反应：

1. **第一个 Chunk**：作为 New Request 处理，`prompt_token_ids` 完整下发，数据正确。
2. **后续 Chunk**：Request 状态变为 Cached/Running。由于未下发新的 Token IDs，First PP Stage 的 `input_batch.token_ids_cpu` 对应区间未被本轮刷新。
3. **数据残留与复用**：在多并发场景下，Batch Row 的复用（Reuse）和重排（Condense）频繁发生。未被刷新的 `token_ids_cpu` 中残留了旧值（可能是前一个 Request 的数据，或当前 Request 前一个 Chunk 的中间数据）。
4. **错误读取**：Ascend Runner 在执行 `index_select` 时，从 `token_ids_cpu` 中 Gather 输入 ID，从而读取到 Stale（陈旧）的 Token IDs。
5. **现象解释**：这解释了为何会出现"第二个 Chunk 读到第一个 Chunk 中间的 Token"甚至"读到其他 Request 的 Token"的现象，即 Prompt 污染。

## 解决方案

修复的核心思路是：在 PP 异步模式下，不再盲目依赖 `prev_sampled_token_ids`，而是根据当前请求是否包含 Prefill 或 Chunked-Prefill 的 Token，动态决定是否下发 `new_token_ids`。

### 优化逻辑

不需要在 `if self.use_pp:` 中全量发送 `new_token_ids`，而是增加条件判断：仅在 **Async PP** 且 **本轮包含 Prefill/Chunked-Prefill Prompt Token** 时发送；对于纯 Decode 阶段，仍走 `prev_sampled_token_ids` 的快路径。

### 代码实现示例

```python
## 在 Scheduler 逻辑中，针对 PP 异步场景的优化判断
num_tokens = num_scheduled_tokens[req_id] - len(spec_decode_tokens.get(req_id, ()))
## 判断当前请求是否还有未计算的 Prompt Token (即处于 Prefill 或 Chunked Prefill 阶段)
has_prefill_tokens = req.num_computed_tokens < req.num_tokens

if self.use_pp and (
    not self.scheduler_config.async_scheduling or has_prefill_tokens
):
    # 如果是非异步 PP，或者当前请求包含新的 Prompt Token，则下发完整的 token ids
    token_ids = req.all_token_ids[
        req.num_computed_tokens : req.num_computed_tokens + num_tokens
    ]
    new_token_ids.append(token_ids)
else:
    # 否则，对于纯 Decode 阶段，依赖 prev_sampled_token_ids 机制
    # (原有逻辑保持不变)
    pass
```

### 效果验证

应用上述修复后，在相同的 PD 分离、PP 并行、多并发及异步调度配置下：

1. **精度恢复**：长文本理解数据集准确率恢复至预期水平，与 PD 混部场景一致。
2. **稳定性提升**：多并发场景下不再出现 Prompt 污染现象，生成内容语义连贯且准确。
3. **性能保持**：纯 Decode 阶段仍利用 `prev_sampled_token_ids` 快路径，未引入额外的通信开销，保持了异步调度的性能优势。

## 总结与建议

本次问题表明，在复杂并行策略（PP + Async）与分块处理（Chunked Prefill）结合时，状态同步机制需要特别关注。针对类似场景，建议开发者注意以下几点：

1. **状态同步一致性**：在异步流水线并行中，确保所有必要的输入数据（特别是非采样生成的 Prompt Token）都能正确同步到各个 Stage，避免依赖隐含的 Broadcast 机制处理非连续数据。
2. **并发下的内存复用安全**：在多并发 Batch 复用场景下，务必确保在每次迭代前对 `input_batch` 等共享缓冲区进行正确的刷新或隔离，防止 Stale Data 污染。
3. **精细化调度策略**：区分 Prefill 和 Decode 阶段的数据需求，采用差异化的 Token ID 下发策略，既能保证精度，又能优化通信效率。

通过上述优化，我们成功解决了 vLLM-Ascend PD 分离场景下的精度异常问题，为高并发、长文本的大模型推理服务提供了更可靠的保障。

