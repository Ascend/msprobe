# 昇腾 NPU 上多模态大模型梯度范数尖刺：定位思路与优化方案

## 一、 背景概述

在多模态大模型（尤其是扩散模型架构）的训练实践中，梯度范数（Grad Norm）异常尖刺是常见的数值稳定性挑战。此类尖刺通常指示模型在特定时间步出现了梯度爆炸或激活值发散，轻则导致收敛曲线震荡、训练效率下降，重则可能引发训练中断。在近期针对多模态扩散模型的训练迭代中，我们观察到该现象在特定数据并行（DP）配置下呈现规律性触发，严重影响了训练链路的稳定性与收敛可靠性。

为彻底解决该问题，我们展开了系统性的数值追踪与算法级优化，旨在明确尖刺生成机理，并构建高鲁棒性的训练稳定化策略。通过深入分析激活值传播路径与时间步调制机制，我们定位到了触发异常的核心数据特征，并提出了针对性的规避方案，为多模态模型的高效、稳定训练提供了可复用的工程实践参考。

## 二、 问题定位过程

### 2.1 现象复现与初步收敛

开启确定性随机种子进行从头训练，可在第 160 步稳定复现 Grad Norm 尖刺现象。
![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/gradnorm_spike_step160.png)

从第 150 步断点续训时，尖刺现象转移至第 163 步。由于优化器 Checkpoint 保存失败，模型状态并非完全一致的续训状态。但对比发现，从头训练与续训的尖刺数据表现高度一致，后续分析统一以“第 160 步尖刺”为基准展开。
![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/gradnorm_spike_step163_resume.png)

### 2.2 梯度与激活值分布分析

**【前向激活值存在扩大现象，参数异常系前向激活过大导致】**

1. **参数梯度分布**：对比第 159 步（尖刺前）与第 161 步（尖刺后）的参数梯度分布，正常步梯度值基本维持在 **0.7** 以下。而在第 160 步（尖刺步）中，将 rank7 与 rank0-6 分开绘制后可发现，rank7 出现异常大值**显著放大（远超正常阈值）**。由此初步定位尖刺由 rank7 触发。由于开启了 DP8，rank7 的模型权重与数据流独立，后续可针对该 rank 进行专项分析。
   ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/param_grad_distribution_rank7.png)
2. **反向激活值梯度**：Dump 数据显示，尖刺步的反向激活值梯度普遍高于正常步，且深层激活值梯度已出现异常放大。
   
   ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/backward_activation_grad_diff.png)
3. **前向激活值 Norm**：尖刺步的前向激活值 Norm 出现非正常的阶梯式上升。
      ![](../figures/cases/ascend_multimodal_gradnorm_spike_localization/forward_activation_norm_spike.png)
4. **反向首层计算追踪**：对反向传播的第一个层附近进行插桩分析，输出 `x` 激活值与输入 `x` 激活值梯度均正常，但输入 `e` 的激活值梯度明显偏大。`e` 的梯度与 Linear 输出梯度及 `self.norm(x)` 密切相关，Norm 输入数值分布呈现显著差异。结合前向激活变化趋势，异常源头可锁定在前向计算阶段。
   ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/first_layer_backward_trace.png)

### 2.3 前向激活异常溯源

**【前向激活值的极小值不断扩大是 Norm 放大的根因，其他 Step 极小值会先增大后稳定】**

1. 以 LayerNorm 观察 Norm 变化，发现第 160 步的 Norm 输入从网络起始层就开始持续变大，而第 159 步在第 8 层之后即可恢复稳定。
   ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/layernorm_norm_trend.png)
2. 进一步分析发现，主要是激活值的 **Min 值**在持续变小（Max/Mean 值与其他 Step 无明显差异）。
   ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/activation_min_shrinking.png)
3. 以 Self-Attention 前的 `mul_` 算子代表各层输入，观察 Min 值变化。发现 `__mul__` 最小值异常在浅层（第 4 层，`mul_42`）已初现端倪。数值对比显示，第 160 步极小值与其他步差异显著（159步：-5.625，160步：-9.5）。
   
   ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/mul_min_layer4_diff.png)
   

### 2.4 极小值维度特征分析

**【极小值集中在 4120 维，从第 2 层开始逐渐扩大，其他 Step 该维度初始值即较小】**

1. 展开 `mul` 算子输入输出：
   
   - `input0: norm(x)` (depth20)：存在多个较小值。
          ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/mul_input0_small_values.png)
   - `output` (depth20)：极小值 -9.5 明确出现在 **4120 维**。
     
     ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/mul_output_dim4120_min.png)
   - `input1 e[1]`：4120 维的放缩倍数明显偏大（2702维：0.0859 | 4120维：0.8164）。
2. 逐层统计 `mul` 绝对值最大值，发现 4120 维的值在第 160 步持续扩大，而其他 Step 无此现象。由于 159-160-161 步的 `input1 e[1]` 整体分布相近，可确认 **4120 维的局部放大**是核心差异点。
   ![](../figures/cases/ascend_multimodal_gradnorm_spike_localization/mul_absmax_per_layer_1.png)

![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/mul_absmax_per_layer_2.png)

![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/mul_absmax_per_layer_3.png)

![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/mul_absmax_per_layer_4.png)

### 2.5 调制信号与 Timestep 关联分析

**【第 160 步 e[2] 在 4120 维度的绝对值较大，逐层放大 Self-Attention 结果，Timestep 较小时易触发调制放大现象】**

1. 插桩打印第 0 层 4120 维绝对值变化，发现 Self-Attention 输出乘以 `e[2]` 后，差异被显著放大（160步：1.125 vs 159步：0.2929）。
      ![](../figures/cases/ascend_multimodal_gradnorm_spike_localization/layer0_dim4120_abs_trace.png)
2. 对比发现，第 160 步的 `e[2]` 在该维度存在明显异常。
   
   ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/e2_dim4120_anomaly_1.png)
   
   ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/e2_dim4120_anomaly_2.png)
3. 该值由 Timestep 经过 Embedding + Time Projection 调制得出。经 CPU 独立验算，调制过程数学计算无误。
4. 可视化 Timestep 调制后与线性层第一个乘法 `sinusoidal @ embedding w1[4120]` 发现，第 160 步 Timestep 的 Sin/Cos 分布与其他步差异显著，与 Embedding 乘法后产生较大输出值。
   
   - 160步 t11.8 output: -0.0334（较大）
     
     ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/timestep_t11_8_output.png)
   - 159步 t180 output: -0.0036
     
     ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/timestep_t180_output.png)
   - 161步 t56 output: -0.0044
     
     ![image](../figures/cases/ascend_multimodal_gradnorm_spike_localization/timestep_t56_output.png)

## 三、 根因分析

经系统性追踪，该 Grad Norm 尖刺的根因可归结为：**模型在训练过程中遇到了罕见的 Timestep 边缘值**。

在特定数据并行 Rank 上，特定 Timestep 索引（Index 999，对应物理值约 11.8694）触发了非常规的调制信号。该信号在 Embedding 维度 4120 处与权重矩阵相乘后，产生显著偏离常规分布的放大系数。在扩散模型的前向传播中，该异常系数随网络层数逐层累积，导致激活值极小值持续收缩、Norm 值异常膨胀，最终在反向传播时引发梯度范数尖刺。此现象属于扩散模型时间步调制机制在特定数据分布下的数学特性，可通过算法层策略进行有效规避与稳定化。

## 四、 优化方案与实施

为提升训练链路的鲁棒性，我们采用**Timestep 映射规避策略**。当数据并行组即将采样的 Timestep 索引为 999 时，通过映射逻辑将其替换为分布更稳定、历史验证充分的 Timestep 范围（索引 600-900 区间），从而避开边缘调制信号引发的数值放大效应。
