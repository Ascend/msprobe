# 同代码同数据集下Loss差异：基于昇腾CANN的定位与解决实践

## 背景概述

在基于昇腾 CANN 软件栈进行大模型训练时，将 CANN 从 `8.0.RC1.beta1` 升级至 `8.1.RC1` 后，观察到训练 Loss 出现非预期波动。尽管开启了确定性计算（Deterministic Calculation）并固定了随机种子，首个出现 Loss 差异的 Step 仍不固定，重复运行同一模型时部分算子输出也存在差异。本文记录了从现象复现、Dump 数据分析、环境隔离验证到根因定位的全过程，为类似场景下的精度对齐问题提供排查思路与参考。

## 问题现象与初步分析

### 现象描述

- **版本切换影响**：在 CANN 8.0.RC1.beta1 环境下，多次运行模型均未出现异常；切换至 CANN 8.1.RC1 后，Loss 曲线出现抖动。
- **非确定性表现**：开启确定性开关后，首次出现差异的 Step 不固定，初步怀疑存在隐式的非确定性因素或环境干扰。
  
  ![image](../figures/cases/ascend_same_code_loss_diff_cann_localization/loss_fluctuation_phenomenon.png)

### 初步定位思路

1. **Dump 统计量**：从第 400 步开始 Dump 梯度范数（Grad Norm）等统计量，定位首个出现异常的节点。
2. **排除随机性**：通过固定随机种子和重复运行 Step 0，排除随机数生成器（RNG）状态不一致导致的差异。
3. **环境隔离**：搭建 Docker 环境隔离外部干扰，采集 Step 0 数据进行对比，验证是否为底层环境或 CANN 版本引入的问题。

## 排查过程

### Dump 配置与调试

在初步尝试中，遇到了以下技术问题并逐一解决：

1. **Dump 路径错误**：初始配置中 Dump 目录路径有误，修正为 `./dump/` 后重新拉起任务。
2. **性能瓶颈**：全量 Dump 导致单步耗时过长、采集开销极大，因此调整策略，仅针对关键 Step（如 Step 0）进行高精度采集。
3. **代码兼容性报错**：
   - 添加 Dump 工具后，在混合精度优化器步骤中遇到 `TypeError: must be real number, not NoneType` 错误，原因是 `grad_norm` 为 `None`。
   - 通过更新相关依赖包及修改框架代码规避该问题，确保 Dump 流程可正常执行。
4. **Debugger 启动异常**：第二次 Dump 时未进入 `debugger.start()` 流程，经排查发现与 Checkpoint 保存目录冲突有关，更换 Dump 目录后成功采集数据。

### 数据对比分析

在成功采集两次重复运行的 Step 0 数据后，通过精度对比工具分析发现：

- **算子差异定位**：多个算子存在差异，其中差异最显著的通信算子为 `all_gather`。

![](../figures/cases/ascend_same_code_loss_diff_cann_localization/all_gather_op_diff_1.png)
![](../figures/cases/ascend_same_code_loss_diff_cann_localization/all_gather_op_diff_2.png)

- **初步怀疑方向**：
  - CANN 8.1.RC1 版本适配引入的差异。
  - 运行环境存在干扰。
  - 模型代码逻辑问题。

鉴于 CANN 8.0.RC1.beta1 下多次运行稳定，基本排除模型代码逻辑问题。而 CANN 8.1.RC1 理论上不应导致如此多算子同时异常，因此重点怀疑环境或特定算子实现问题。

### 并行策略与流水调度分析

在 64P（TP=8, PP=2, VPP=2, DP=4, EP=2, GBS=512, MBS=2）的配置下，深入分析了并行组划分与流水调度：

- **并行组配置**：
  
  - TP Groups：`[[0-7], [8-15], ..., [56-63]]`
  - EP Groups：`[[0,8], [16,24], ...]`
  - DP Groups：`[[0,8,16,24], ...]`
  - PP Schedule：`rank 8 module0 -> rank 40 module 0 -> rank 8 module 1 -> rank 40 module 1`
- **Dump 数据异常**：
  
  - Rank 8 第二次 Dump 的前反向传播数据量明显多于第一次。
  - Rank 24 第一次 Dump 的前反向传播数据量明显多于第二次。
  - 其他 Rank 的 MD5 值一致。

![](../figures/cases/ascend_same_code_loss_diff_cann_localization/rank_dump_data_inconsistency.png)

- **初步推断**：数据量不一致暗示流水调度（Pipeline Schedule）可能存在逻辑缺陷，导致部分 Rank 执行了多余的计算步骤。尝试关闭 `overlap_1f1b` 优化以验证假设。

### 最终根因定位

在进一步采集 FA（Flash Attention）算子的反向输出数据时，发现 FA 算子反向输出存在差异。结合 CANN 8.1.RC1 版本特性，进一步分析怀疑：FA 算子反向实现中数据搬迁操作前后缺少必要的同步机制，存在隐式竞争条件（Race Condition），在特定并行配置下引发浮点结果的微小差异。

**解决方案**：

使用包含 FA 算子修复补丁的新版本包进行更新。更新后，重复运行模型，Loss 差异消失，训练精度恢复正常。

## 根因总结

| 问题现象 | 特定并行配置下 FA（Flash Attention）算子反向输出存在差异 |
| :--- | :--- |
| **根本原因** | FA 算子反向实现中数据搬迁操作前后缺少严格的同步机制，导致在特定并行配置下，不同线程/进程间的数据访问顺序不一致，进而引发浮点计算结果的微小差异，最终累积为 Loss 波动。 |
| **解决方案** | 升级至包含 FA 算子同步机制修复补丁的 CANN 版本。 |

## 经验与建议

1. **版本升级验证**：在升级 CANN 或底层库版本时，建议先在小规模数据集或单卡环境下进行确定性测试，快速识别潜在的算子级精度回归问题。
2. **Dump 策略优化**：对于大规模分布式训练，全量 Dump 成本极高。建议优先使用统计量（如 Grad Norm、Loss）进行初步筛查，定位到具体 Step 和 Rank 后，再针对关键算子进行细粒度 Dump。
3. **并行调试技巧**：当发现不同 Rank 的计算量或数据量不一致时，应重点检查 Pipeline Schedule 和通信原语（如 All-Gather、All-Reduce）的实现逻辑，确认是否存在多余的通信或计算步骤。
4. **算子兼容性**：关注官方发布的算子修复公告，特别是涉及 Flash Attention 等高性能算子的版本更新，及时应用补丁以规避已知的并发竞争问题。
