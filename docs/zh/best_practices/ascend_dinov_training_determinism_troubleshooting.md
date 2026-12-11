# 基于昇腾的DINOv2模型训练非确定性计算定位与解决实践

## 背景概述

在基于昇腾NPU进行深度学习模型训练时，确保多次运行结果具有高度确定性（Deterministic）是模型调试、超参搜索及结果复现的关键前提。实际开发中，开发者常遇到即使固定随机种子与训练配置，重复运行仍出现Loss无法对齐或中间层Tensor存在微小差异的现象。本文以DINOv2模型在NPU上的训练实践为例，梳理了从现象排查、算子级定位到最终解决非确定性计算问题的完整技术路径，为同类场景提供可复用的排查思路与优化方案。

## 问题现象与初步排查

在DINOv2模型于NPU集群进行重复训练时，发现两次运行的Loss曲线无法完全对齐。为定位差异来源，开发者首先通过手动Hook采集关键Linear层的Tensor数据。对比发现，前向传播结果完全一致，但反向传播阶段存在细微差异。对异常Tensor进行单算子复现后，进一步怀疑是确定性计算未完全生效或随机种子未正确固定。

初步排查聚焦于随机种子初始化位置。经检查，`seed_all()` 接口调用位置偏后，未能覆盖模型初始化及部分前向计算阶段。将种子设置提前，并配合采集配置 `"summary_mode": "md5"` 进行八卡并行验证，初期数据显示各节点统计值已趋于一致，异常Linear层差异消失。
![八卡并行训练各节点MD5统计值对齐对比，种子前置后异常Linear层差异消失](../figures/cases/ascend_dinov_training_determinism_troubleshooting/md5_summary_aligned.png)

为验证长期训练的稳定性，开发者继续运行100个Step并采集Step 100的最终状态。结果显示，Loss差异依然存在，表明仅固定基础随机种子并未彻底解决底层算子的非确定性计算问题，需进入深度排查阶段。

## 深度定位与排查过程

### 1. 精度采集与差异定位

通过精度采集工具获取详细Dump数据，发现Rank 0-6存在MD5值不一致；Rank 7在 `Tensor.masked_fill.23.backward`、`Functional.linear.298.backward` 及 `Module.model.sem_seg_head.predictor.decoder.layers.8.cross_attn.value_proj.Linear.backward.0` 等节点出现极小范围的Max/Inf/NaN差异。这表明随机性固定仍未完全收敛，存在精度下降风险。

### 2. 算子级溯源分析

对 `masked_fill.23` 的反向输入进行链路追溯，发现其数据来源于 `MultiScaleDeformableAttnFunction` (MSDA) 的Attention计算。经与算子侧特性对齐，确认当前模型使用的MSDA融合算子在NPU上暂未适配严格的确定性计算模式，导致每次前向/反向计算存在微小浮点差异。

针对该问题，初步规划两条技术路径：

* **路径一**：将融合算子MSDA拆解为多个基础小算子拼接实现，通过基础算子的确定性特性覆盖整体逻辑。
* **路径二**：将MSDA算子强制路由至CPU执行，依赖CPU算子的确定性支持规避NPU差异。

### 3. 方案验证与迭代

**尝试方案一：MSDA拆解为小算子拼接**
![MSDA融合算子拆解为多个基础小算子拼接的调用链路结构示意](../figures/cases/ascend_dinov_training_determinism_troubleshooting/msda_decompose_to_small_ops.png)

完成代码替换后重新采集Dump数据，发现差异依然存在。进一步分析确认，融合算子无法直接走CPU执行，且拆解后的小算子链路中，差异源头转移至 `multi_scale_deformable_attn_pytorch` 内部的 `grid_sample` 函数。

**现象确认：**
Rank 1-7的 `dump.json` 首处差异由 `Functional.grid_sample.74.backward` 引入。
![dump.json精度比对结果，首处差异出现在grid_sample反向传播节点](../figures/cases/ascend_dinov_training_determinism_troubleshooting/grid_sample_first_diff.png)

**尝试方案二：grid_sample路由至CPU**
针对定位到的 `grid_sample` 算子，尝试将其输入参数 `value_l_` 和 `sampling_grid_l_` 强制迁移至CPU执行。
![grid_sample算子输入参数强制迁移至CPU执行的代码修改示意](../figures/cases/ascend_dinov_training_determinism_troubleshooting/grid_sample_cpu_routing.png)

采集结果显示，该节点差异已消除。但Dump数据表明，模型其他位置仍存在 `grid_sample` 调用引发的差异，说明当前修复仅覆盖了局部节点。

**最终优化：全局接口级路由**
为避免逐个节点修改带来的维护成本与潜在报错，开发者直接从 `torch.nn.functional` 层面拦截 `grid_sample` 调用，将其统一路由至CPU执行。经脚本自动化比对与现场测试验证，多次重复运行后Loss与中间层数据完全一致，精度对齐问题彻底解决。
![全局接口级路由后多次重复训练Loss与中间层数据完全一致的比对结果](../figures/cases/ascend_dinov_training_determinism_troubleshooting/final_aligned_result.png)

## 根因分析

本次Loss无法对齐的根本原因在于：模型依赖的 `mmcv` 库中的 `MSDA` 融合算子，以及 `PyTorch` 原生 `grid_sample` 算子，在当前软件栈版本下对NPU端确定性计算（Deterministic Computation）的支持尚不完善。在开启确定性模式或固定随机种子后，这些算子内部仍会采用非确定性算法路径，导致多次运行的浮点计算结果产生微小偏差。在反向传播与多Step累积下，最终表现为Loss曲线无法对齐。

## 解决方案与最佳实践

### 1. 短期规避方案

* **算子拆解替换**：对于暂未适配确定性计算的融合算子（如MSDA），可尝试将其拆解为标准基础算子拼接实现，利用基础算子的确定性特性保障整体链路稳定。
* **关键算子CPU路由**：针对明确引入差异的算子（如 `grid_sample`），可通过修改 `torch.nn.functional` 接口或自定义Hook，将其计算任务迁移至CPU执行，以CPU算子的确定性支持覆盖NPU差异。

### 2. 长期版本升级方案

昇腾软件栈已持续优化算子确定性计算能力。`grid_sample` 等算子的NPU确定性支持已在后续版本中完善。建议开发者升级至 **torch_npu >= 26.1.x** 及 **CANN >= 9.1.x** 版本，即可原生支持相关算子的确定性计算，从根本上避免此类精度对齐问题，同时保持NPU的高性能训练优势。

### 3. 确定性计算最佳实践

在模型训练与迁移过程中，为确保结果可复现，建议遵循以下规范：

* **种子固定前置**：`seed_all()` 及 `torch.use_deterministic_algorithms(True)` 必须在模型实例化、数据加载器初始化及任何算子执行前调用，确保全局状态一致。
* **数据流确定性**：配置 `DataLoader(shuffle=False, num_workers=0)`，固定Batch读取顺序；对于生成式噪声或随机掩码，建议在训练设备外预生成并序列化加载。
* **精度监控机制**：结合 `msprobe` 等工具定期采集关键层Tensor的MD5/Max/Sum指标，采用二分法定位差异算子，快速收敛排查范围。

