# MindSpeed-RL 重复训练 Loss 不一致：定位 HCCL 确定性配置失效并修复

本文档介绍MindSpeed-RL重复训练场景中Loss不一致问题的排查过程、根因分析与解决方案，通过逐层剥离数据分发、随机采样等因素定位到通信算子的确定性配置失效问题，并给出修复版本与配置建议，适用于需要排查确定性对齐问题的用户。

## 1. 背景概述

在 MindSpeed-RL 的重复训练场景中，即使固定了随机种子（Seed）并对齐了输入数据，多次运行的 Loss 值仍可能出现不一致现象。这种非确定性行为会严重影响模型训练的复现性和结果的可比性，增加调试与迭代成本。

本文记录了该问题的完整排查过程、根因分析及对应解决方案。通过逐层剥离数据分发、随机采样等因素，最终定位到通信算子的确定性配置失效问题，并给出了修复版本与配置建议，为后续类似场景下的确定性调试提供参考。

## 2. 问题排查过程

### 2.1 初步定位：数据分发顺序影响

首先，通过 Dump 数据对比发现，`transferdock` 模块在分发 Batch 输入时存在顺序随机性。为解决此问题，首先对 `transferdock` 进行了保序处理，确保输入数据的顺序一致性。

经过对齐后，部分变量（如模型权重、梯度等）能够保持一致，但仍有部分中间变量无法对齐，表明问题根源不在数据输入层面。

![transferdock保序处理后模型权重与梯度变量对比结果，部分变量已对齐，中间变量仍存在差异](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/transferdock_align_result_1.png)

![transferdock保序后另一组变量的数值对齐对比，部分中间变量数值仍不一致，表明问题不在数据输入层面](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/transferdock_align_result_2.png)

### 2.2 排除随机采样干扰

为了排除 `multinomial` 采样带来的随机性影响，测试中将 `multinomial` 替换为固定值，并固定了 `transferdock` 中的 Index。

**现象：** 尽管输入数据和采样逻辑均已固定，Loss 依然不固定。这表明问题出在计算过程本身，而非数据准备阶段。

![将multinomial采样替换为固定值后两次运行的Loss差异对比，Loss曲线仍不一致](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/multinomial_fixed_loss_diff_1.png)

![输入数据与采样逻辑均固定后另一组Loss对比结果，曲线差异表明问题出在计算过程本身](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/multinomial_fixed_loss_diff_2.png)

### 2.3 深入计算层：Reduce-Scatter 算子异常

重新采集数据后，重点检查了 `compute_prob_logs` 中的通信算子。发现 `reduce_scatter` 算子在输入完全一致的情况下，输出结果却存在差异。

**第一次运行：**

![第一次运行时reduce_scatter算子输入一致情况下的输出数值对比，输出结果存在差异](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/reduce_scatter_run1_diff.png)

**第二次运行：**

![第二次运行时reduce_scatter算子输出的数值对比，与第一次运行同样出现输出不一致](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/reduce_scatter_run2_diff.png)

![第二次运行中reduce_scatter输出差异的明细数据展示，逐元素对比可见部分数值不一致](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/reduce_scatter_run2_detail.png)

### 2.4 根因分析：HCCL 确定性配置优先级

针对 `reduce_scatter` 的非确定性输出，进一步检查了底层通信库 HCCL 的配置：

1. **检查环境变量：** 通过 `grep -rn HCCL_DETER` 确认环境中是否设置了确定性相关变量。
2. **检查算子算法：** 通过 `grep -rn algName | grep -i reduce_scatter` 查看底层调用的具体算法实现。
3. **发现非确定性算子：** 日志显示底层选择了非确定性算法。

![终端执行grep -rn HCCL_DETER检查确定性环境变量设置的回显结果](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/hccl_config_check_1.png)

![终端执行grep -rn algName并过滤reduce_scatter的日志回显，显示底层选用的算法名称](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/hccl_config_check_2.png)

**关键发现：**

虽然代码中开启了`HCCL_DETERMINISTIC`环境变量，但HCCL配置项的优先级高于环境变量。具体而言：

- 配置项`hcclBufferSize`优先级高于环境变量`HCCL_BUFFSIZE`
- 配置项`hcclDeterministic`优先级高于环境变量`HCCL_DETERMINISTIC`

![HCCL配置项与环境变量优先级对照，重设对应配置项时其优先级高于同名环境变量](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/hccl_config_priority.png)

## 3. 问题根因

在 PTA (Platform Technology Adapter) 内部初始化 `HcclCommInitRootInfoConfigInner` 时，重设了 `BUFFSIZE` 且默认将 `hcclDeterministic` 传值为 `false`。由于配置项优先级高于环境变量，导致即使设置了 `HCCL_DETERMINISTIC=true`，底层通信仍使用了非确定性算法，从而引发 `reduce_scatter` 输出不一致，最终导致 Loss 波动。

![PTA内部初始化HcclCommInitRootInfoConfigInner的代码片段，重设BUFFSIZE并将hcclDeterministic传值为false](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/pta_hccl_init_code.png)

## 4. 解决方案

该问题已在 **FrameworkPTAdapter 7.3.0** 版本（发布于 2025-12-30）中修复。

**修复内容：**

移除了 PTA 内部重设 `BUFFSIZE` 的逻辑，确保 `hcclDeterministic` 配置能够正确生效，从而保证通信算子的确定性。

![升级到修复版本后重复训练的Loss对比结果，多次运行结果保持一致，确定性恢复](../figures/cases/ascend_mindspeed_rl_loss_inconsistency_hccl_determinism/fixed_deterministic_result.png)

**建议：**

若遇到类似确定性对齐问题，请检查 HCCL 相关配置项的优先级，确保使用高优先级的配置项（如 `hcclDeterministic`）而非仅依赖环境变量，并升级至包含上述修复的版本。

