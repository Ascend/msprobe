# 昇腾确定性计算失效：Buffer Size配置冲突定位与解决

本文档介绍昇腾确定性计算失效问题的排查过程，定位到自定义通信组 Buffer Size配置与确定性机制的冲突并给出解决方案，适用于需要解决训练结果不可复现问题的分布式训练开发人员。

## 背景概述

在分布式训练场景中，为确保模型训练的可复现性与精度对齐，通常需要开启通信确定性与算子计算确定性。本文记录了开启确定性配置后连续两次运行结果仍不一致问题的排查过程，定位到自定义通信组 Buffer Size 配置与确定性机制的冲突，并给出解决方案，为类似场景提供参考。

## 问题现象与初步定位

### 现象描述

在开启 `HCCL_DETERMINISTIC=true` 及算子确定性参数后，模型运行两次，输出结果存在差异。

### Dump 数据分析

通过采集 `reduce_scatter` 算子的输入输出数据进行对比，发现：

- **输入一致性**：各卡在该算子前的输入数据完全一致。
- **输出差异性**：各卡在该算子后的输出数据不一致。

![Dump数据对比表显示reduce_scatter算子各卡输入数据完全一致，用于排除输入侧差异](../figures/cases/ascend_determinism_buffer_size_config_conflict/reduce_scatter_input_compare.png)

![Dump数据对比表显示reduce_scatter算子各卡输出数据不一致，定位差异出现在该算子](../figures/cases/ascend_determinism_buffer_size_config_conflict/reduce_scatter_output_diff.png)

### 差异规律分析

对差异数据进行可视化 Diff 分析及 CSV 原始数据规律性检查，结果显示差异**无规律**，且不符合常见的数值溢出或精度丢失特征。这表明问题并非源于计算本身的数值不稳定，而是**确定性机制可能未生效**，导致执行路径或资源分配存在随机性。

![差异数据可视化Diff分析结果，差异分布零散无规律，不符合溢出或精度丢失特征](../figures/cases/ascend_determinism_buffer_size_config_conflict/diff_visualization.png)

![差异数据CSV原始数据规律性检查结果，逐行核对后确认差异值呈随机无规律分布](../figures/cases/ascend_determinism_buffer_size_config_conflict/csv_raw_data_check.png)

## 深入排查过程

### 基础配置确认

首先确认基础环境配置是否符合确定性要求：

1. **HCCL 确定性开关**：确认环境变量 `HCCL_DETERMINISTIC` 已开启。
   
   ![环境变量检查界面显示HCCL_DETERMINISTIC确定性开关已开启的配置项结果](../figures/cases/ascend_determinism_buffer_size_config_conflict/hccl_deterministic_env_check.png)
2. **内存对齐**：确认通信算子涉及的内存地址已正确对齐。
   
   ![内存对齐检查结果截图，确认通信算子涉及的内存地址已按要求正确对齐](../figures/cases/ascend_determinism_buffer_size_config_conflict/memory_alignment_check.png)
3. **通信拓扑**：确认当前通信拓扑结构正常。
   
   ![通信拓扑查询结果截图，显示当前集群通信拓扑结构正常的设备连接关系](../figures/cases/ascend_determinism_buffer_size_config_conflict/communication_topology_check.png)

### 算子执行路径分析

关键发现：通过日志和调用栈分析，确认当前实际执行的通信算子**并非确定性算子**。

![日志与调用栈截图显示实际下发的通信算子为非确定性算子，与已开启的确定性配置不符](../figures/cases/ascend_determinism_buffer_size_config_conflict/non_deterministic_op_execution.png)

既然配置了确定性，为何底层仍调用非确定性算子？需进一步分析算子下发逻辑。

## 根因分析

### 冲突点定位

问题根源在于自定义通信 Group Buffer Size 功能的配置获取逻辑：

1. 框架层（Pta）向 HCCL 请求获取当前的 Config 配置。
2. 基于获取的 Config，设置独立的 Buffer Size。

### 机制冲突详解

在获取 Config 的过程中，HCCL 返回的是一个**默认值 Config**。在该默认 Config 中，确定性计算相关的标志位默认值为 `false`。

当框架层基于此默认 Config 进行后续处理（如设置 Buffer Size）时，由于未显式保留或传递原有的确定性配置，导致确定性计算标志位被重置为 `false`。因此，尽管上层开启了确定性开关，但在底层 HCCL 初始化或配置阶段，确定性计算并未被真正固定，从而导致每次运行时可能选择不同的执行路径，造成结果不一致。

![HCCL返回的默认值Config内容截图，其中确定性计算相关标志位取值为false](../figures/cases/ascend_determinism_buffer_size_config_conflict/default_config_deterministic_false.png)

## 解决方案

为确保在自定义通信 Group Buffer Size 功能下确定性计算依然生效，需对配置获取逻辑进行优化：

1. **保留确定性标志位**：在从 HCCL 获取 Config 后，显式检查并保留 `deterministic` 相关标志位，避免被默认值覆盖。
2. **显式传递配置**：在设置 Buffer Size 前，确保将用户配置的确定性参数正确合并到 HCCL Config 中，再下发给底层通信库。
3. **验证修复**：修复后，重新运行两次测试，确认 `reduce_scatter` 等通信算子均走确定性路径，且输出结果完全一致。

## 解决版本

该问题已在 FrameworkPTAdapter 7.3.0 版本（发布于 2025-12-30）中通过将用户配置的确定性参数正确合并到 HCCL Config 中，获取后检查并保留确定性标志位进行修复

## 总结

在分布式训练系统开发中，自定义配置功能（如独立 Buffer 管理）需特别注意与系统级特性（如确定性计算）的兼容性。建议在涉及底层通信配置修改时，进行全量配置项的透传与校验，防止因默认值覆盖导致关键特性失效。

