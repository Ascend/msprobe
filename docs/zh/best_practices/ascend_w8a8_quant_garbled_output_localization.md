# Atlas 800I A3 上 W8A8 量化模型推理输出乱码定位与解决

## 背景概述

在服务器部署 W8A8 量化的 MoE 大语言模型时，BF16 原始权重回复正常，量化权重却出现乱码，影响量化版本可用性。本文记录了从图模式排查、首 token 对齐、逐层比对到算子替换的定位过程，并给出规避方案与修复版本，为同类问题提供参考。

## 问题现象

**环境与配置**

- 设备：Atlas 800I A3
- vLLM-Ascend版本：0.23.0
- 模型：某 MoE 大语言模型（BF16 原始权重 / W8A8 量化权重）
- 并行配置：TP=16，开启 MTP

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/env_and_config.png)

在 TP=16、开启 MTP 的配置下，BF16 原始权重回复正常，W8A8 量化权重回复异常。

提问：请介绍李白和他的代表作，详细描述他的生平和文学成就。

正常回复：`# 李白：盛唐浪漫主义诗歌的巅峰`

异常回复：`#!<think:opensource`

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/normal_vs_garbled_reply.png)

## 定位过程

### 步骤 1：确认是否由图模式导致

原启动配置默认开启图模式。先关闭图模式进行复现实验，问题仍可复现，因此后续定位统一在关闭图模式下进行。

### 步骤 2：确认首 token 是否一致

通过 `curl` 请求设置 `max_tokens=1`、`temperature=0`，观察发现首 token 一致。

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/first_token_consistent.png)

### 步骤 3：确认从第几个 token 开始不一致

通过 `curl` 请求设置 `max_tokens=10`、`temperature=0`，确认首 token 一致、后续 token 开始分叉。据此将数据采集范围锁定在前两步。

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/token_divergence_check.png)

### 步骤 4：采集并比对前两步数据

分别采集 BF16 原始权重与 W8A8 量化权重的前两步数据，进行可视化比对。

#### 首层输出差异较小

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/layer1_output_small_diff.png)

#### 第二层输出差异明显增大

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/layer2_output_large_diff.png)

#### 第二层数据分析

原始数据经过 SwiGLU 后绝对值量级较小，按 INT8 量化推算，预期 `swiglu_out_scale` 应处于千分之一量级。

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/swiglu_out_scale_expected.png)

但在量化权重下，`swiglu_out_scale` 异常偏大，高出预期数个数量级。

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/swiglu_out_scale_abnormal.png)

**传播链路**

`torch.ops._C_ascend.npu_dequant_swiglu_quant` 计算得到 `swiglu_out_scale`，经 `torch_npu.npu_quant_matmul` 得到 `shared_out`，再经 `all_reduce` 得到第二层输出。据此怀疑 `npu_dequant_swiglu_quant` 的量化 scale 计算存在偏差。

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/propagation_chain_1.png)

![image](../figures/cases/ascend_w8a8_quant_garbled_output_localization/propagation_chain_2.png)

### 步骤 5：替换为小算子验证

将融合算子替换为等价的“反量化 + SwiGLU + 动态量化”小算子组合，进行对比验证：

```diff
- quantized_x, swiglu_out_scale = torch.ops._C_ascend.npu_dequant_swiglu_quant(
-     x=hidden_states,
-     weight_scale=self._shared_experts.gate_up_proj.weight_scale_fp32,
-     activation_scale=pertoken_scale,
-     bias=None, quant_scale=None, quant_offset=None,
-     group_index=None, activate_left=True,
-     quant_mode=1, swiglu_mode=1,
-     clamp_limit=fused_moe_evts.swiglu_limit,
- )
+ # workaround: npu_dequant_swiglu_quant returns unexpected requant scale
+ # use manual dequant + npu_swiglu + npu_dynamic_quant instead
+ hidden_states_fp = hidden_states.to(torch.float32)
+ hidden_states_fp = hidden_states_fp * pertoken_scale.unsqueeze(-1)
+ hidden_states_fp = hidden_states_fp * self._shared_experts.gate_up_proj.weight_scale_fp32.unsqueeze(0)
+ hidden_states_bf = hidden_states_fp.to(torch.bfloat16)
+ quantized_x = torch_npu.npu_swiglu(hidden_states_bf)
+ quantized_x, swiglu_out_scale = torch_npu.npu_dynamic_quant(quantized_x)
```

单条请求的推理结果恢复正常；重新跑评测集，精度达标。

## 定位结论

当输入形状未按 64 对齐时，`torch.ops._C_ascend.npu_dequant_swiglu_quant` 计算得到的 requant scale 与预期不符，偏差经后续量化矩阵乘和 `all_reduce` 逐步放大，最终表现为回复乱码。将融合算子替换为等价小算子组合后，W8A8 推理结果恢复正常。

## 解决方案

vllm-ascend 社区已修复该问题：更新算子内部的平铺（tiling）逻辑，将块级内存需求纳入计算，并新增专用缩放缓冲区以正确管理中间量化值。修复版本为 v0.26.1，升级至该版本即可。

