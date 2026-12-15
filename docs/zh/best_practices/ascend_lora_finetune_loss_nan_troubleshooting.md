# 昇腾 NPU 上 LoRA 微调 Loss 出现 NaN 的排查与解决方案

## 1. 背景概述

在大模型微调过程中，LoRA（Low-Rank Adaptation）因其高效性和低资源消耗被广泛采用。然而，在开启某些性能优化特性（如通信计算融合、参数异步收集等）时，可能因各优化特性之间的时序或同步机制适配差异，导致训练过程中出现 `NaN`（Not a Number）错误。

本文记录了一次在 LoRA 微调场景下，因 `lora_fusion`（LoRA 通信计算融合）与 `overlap_param_gather`（参数异步收集）配置冲突导致前向传播权重出现 `NaN` 的完整排查过程及最终解决方案，旨在为开发者提供排查类似问题的参考。

## 2. 问题现象

在训练过程中，模型在不确定步数后报错：`found NaN in local forward loss calculation`。

- **异常特征**：报错前一步的 `grad_norm` 正常，但随后立即出现 NaN。
- **复现情况**：该问题在开发环境及测试环境中均可稳定复现。

## 3. 排查过程

### 3.1 初步定位：配置差异分析

首先对比正常训练与出现 NaN 的训练配置，发现主要差异在于 `NaN` 检测相关的配置项。

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/nan_check_config_diff_1.png)

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/nan_check_config_diff_2.png)

**尝试复现**：

- 开启 Dump 工具抓取 L0 层数据，在 440 步时未复现。
  
  ![image](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/dump_l0_no_repro.png)
- 关闭 Dump，开启确定性计算（Deterministic），在 470 步、90 步、540 步+ 等不同步数出现 NaN；结合 Debugger 和 `no-check` 模式后，在本地环境 1250 步内未复现。这表明问题可能与特定的执行时序或调试模式有关。

### 3.2 深入分析：锁定 NaN 来源

通过多次实验调整日志间隔（`log_interval`），成功复现并抓取了 NaN 发生时的 L0 层数据：

- `log_interval = 1`：未复现。
- `log_interval = 5`：复现。

抓取数据显示，Rank 0-3 均出现 NaN，其中 Rank 0 的异常模块指向：

`Module.0.module.module.base_model.model.decoder.layers.0.self_attention.linear_proj.LoraParallelLinearMoE`

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/rank0_nan_module.png)

进一步分析该模块的实现，发现当 `lora_fusion=True` 时，调用了自定义的 CCLora（Communication-Computation Fusion LoRA）前反向算子。

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/cclora_impl_analysis_1.png)

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/cclora_impl_analysis_2.png)

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/cclora_impl_analysis_3.png)

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/cclora_impl_analysis_4.png)

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/cclora_impl_analysis_5.png)

**数据追踪结果**：

- Input 数据正常。
- Output（`ax`）出现 NaN。
- 进一步检查发现，权重 `weight_a` 中存在 NaN 值。

基于此，推测 NaN 可能源自 Rank 0 的通信操作或 CCLora 内部的同步问题。

### 3.3 假设验证：CCLora 与同步机制

为了验证 CCLora 是否是根因，进行了以下隔离测试：

1. **关闭 CCLora**：设置 `lora_fusion=False`。
   
   - **结果**：无 NaN 出现，Loss 曲线平滑，但训练性能有所下降。
   - **结论**：NaN 问题与 CCLora 相关，问题出现在 CCLora 执行的融合通信路径上。
   
   ![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/cclora_disabled_loss.png)
2. **修改 CCLora 内部逻辑**：针对融合通信实现进行了多项调整尝试，均未能消除 NaN。
   
   - 尝试使用 MC2 或 CoC 特性。
     
     ![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/mc2_coc_trial.png)
   - 去掉通算融合逻辑。
   - 将异步通信改为同步通信。
     
     ![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/async_to_sync_comm.png)
   - 打开流同步（Stream Synchronization）。
3. **反向传播检查**：检查反向传播过程，发现反向计算正常，但前向传播中的 `weight` 出现 NaN。这提示问题可能发生在参数收集（Gather）阶段，而非计算阶段。

### 3.4 根因定位：参数收集冲突

最后，针对参数收集机制进行测试：

- 关闭 `overlap-param-gather` 参数。
- **结果**：训练恢复正常，无 NaN 出现。

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/overlap_gather_off_fixed_1.png)

![](../figures/cases/ascend_lora_finetune_loss_nan_troubleshooting/overlap_gather_off_fixed_2.png)

**最终结论**：

问题的根本原因是 `lora_fusion`（LoRA 通信计算融合）与 `overlap_param_gather`（参数异步收集）之间存在时序兼容性冲突。在特定配置下，异步参数收集与融合通信算子的执行时序或内存管理存在竞争条件，导致 `weight_a` 在读取时获取到未初始化的脏数据（NaN）。

## 4. 解决方案

考虑到 `overlap_param_gather` 与 CCLora 当前组合使用的适配成本较高且收益有限，目前推荐的解决方案如下：

### 4.1 规避方案（推荐）

在 LoRA 微调场景中，若需使用 `lora_fusion` 以提升性能，请**关闭 `overlap_param_gather`**。

**配置示例**：

```bash
# 关闭参数异步收集，避免与 LoRA 融合通信冲突
--overlap-param-gather false
```

### 4.2 代码侧拦截

在代码层面增加兼容性检查，当检测到同时开启 `lora_fusion` 和 `overlap_param_gather` 时，自动拦截并提示用户，或在 README 中明确标注两者不兼容，防止用户误配。

## 5. 总结

在高性能大模型训练中，开启多种优化特性（如通信融合、异步收集）时，需特别注意各模块间的时序依赖和内存一致性。当遇到难以复现的 NaN 问题时，建议从以下角度入手：

1. **隔离变量**：逐一关闭优化特性，定位具体冲突模块。
2. **数据追踪**：通过 Dump 工具抓取异常步数的中间变量（Input/Output/Weight），确定 NaN 产生的具体算子。
3. **检查同步机制**：重点关注异步操作与同步点之间的潜在竞争条件。

