# 昇腾 NPU 上 vLLM-Ascend 0.20.2rc1 部署 GLM-5.1 精度异常定位与解决实践

本文档介绍昇腾 NPU 上 vLLM-Ascend 0.20.2rc1 部署 GLM-5.1 的精度异常定位与解决实践，记录图编译模式下开启专家并行时输出乱码与精度偏离的排查、根因分析与解决方案，适用于需要在大规模分布式推理场景中定位精度异常的开发者。

## 背景概述

在基于昇腾 NPU 部署大语言模型时，vLLM-Ascend 框架的图编译模式（Graph Mode）与动态执行模式（Eager Mode）在算子融合及通信调度上存在差异。在测试 vLLM-Ascned 0.20.2rc1 版本部署 GLM-5.1（W8A8 量化）时，开启专家并行（Expert Parallel, EP）且使用图编译模式，特定场景下出现输出乱码或精度严重偏离。本文记录了该问题的排查、根因分析与解决过程，为类似场景提供参考。

## 问题描述

### 环境信息

- **模型**：GLM-5.1（W8A8 量化）
- **框架版本**：vLLM-Ascend 0.20.2rc1
- **硬件环境**：昇腾 Atlas 800I A2 双机混部部署
- **对比基准**：vLLM-Ascend 0.18.0 版本（相同配置下正常）

### 现象复现

在双机 DP=2，TP=8，开启 EP 并启用图编译模式的配置下：

1. **中文请求正常**：输入中文指令，模型返回结果符合预期。
2. **英文/复杂逻辑请求异常**：输入英文多步推理问题（如 GPQA 数据集题目），模型输出出现大量乱码、重复字符或无意义片段，且 `finish_reason` 为 `length`。

### 启动参数示例

以下为复现问题的关键启动参数（主节点与从节点仅节点 IP 和 Rank 不同）：

```bash
## 环境变量配置
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD
export HCCL_IF_IP=
export GLOO_SOCKET_IFNAME=bond0
export TP_SOCKET_IFNAME=bond0
export HCCL_SOCKET_IFNAME=bond0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=200
export VLLM_ASCEND_BALANCE_SCHEDULING=1
export VLLM_USE_MODELSCOPE=true

## 启动命令
nohup vllm serve /path/to/models/GLM-5.1-w8a8 \
  --host 0.0.0.0 \
  --port 8902 \
  --data-parallel-size 2 \
  --data-parallel-size-local 1 \
  --data-parallel-start-rank 0 \
  --data-parallel-address  \
  --data-parallel-rpc-port 13389 \
  --tensor-parallel-size 8 \
  --quantization ascend \
  --seed 1024 \
  --served-model-name glm-5.1 \
  --enable-expert-parallel \
  --max-num-seqs 16 \
  --max-model-len 65536 \
  --max-num-batched-tokens 4096 \
  --trust-remote-code \
  --gpu-memory-utilization 0.95 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"fuse_muls_add":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":true}}' \
  > ./vllm.log 2>&1 &
```

## 定位过程

### 参数隔离排查

通过逐步调整启动参数，缩小问题范围：

1. **关闭 EP 并行**：移除 `--enable-expert-parallel` 参数后，英文请求恢复正常。
   - **初步判断**：问题与 MoE（Mixture of Experts）架构或专家并行逻辑强相关。
2. **切换执行模式**：保持 EP 开启，将 `--compilation-config` 中的图模式切换为 Eager 模式（或移除相关图编译配置），输出恢复正常；恢复图模式后问题复现。
   - **初步判断**：问题源于图编译模式下，MOE 层特定算子或通信逻辑的执行差异。

### 精度 Dump 对比分析

利用 `msprobe` 工具对 Eager 模式和 Graph 模式下的 Layer 3（MOE 层）进行 Tensor 数据 Dump 对比：

1. **层间对比**：Layer 0-2 的 Attention 和 MLP 层精度对齐；Layer 3 的 Attention 层对齐，但在经过 MOE 路由及共享专家（Shared Experts）处理后，Graph 模式输出与 Eager 模式出现显著偏差。
2. **数值量级差异**：对比 Layer 3 输出 Tensor，发现 Graph 模式下的数值比 Eager 模式小约一个数量级。
   - **推测**：Graph 模式下可能缺失了多卡间的结果聚合操作（如 All-Reduce），导致各卡仅保留了局部计算结果。

### 算子级 Profiling 分析

由于 Graph 模式下难以直接采集底层堆栈，通过 `torch_profiler` 对比两种模式下的算子执行序列：

1. **关键发现**：
   
   - **Eager 模式**：在共享专家（Shared Experts）计算完成后，显式触发了 `All_Reduce` 算子，用于聚合不同专家并行卡上的结果。
   - **Graph 模式**：在相同位置**缺失**了 `All_Reduce` 算子下发。
2. **代码定位**：
   
   通过 Eager 模式的 Profiling 堆栈，定位到缺失算子的调用源头位于 `vllm_ascend/ops/fused_moe/fused_moe.py` 中的 `_forward_shared_experts` 函数。
   
   关键代码片段如下：
   
   ```python
   # vllm_ascend/ops/fused_moe/fused_moe.py
   def _forward_shared_experts(self, hidden_states: torch.Tensor, fused_moe_evts: FusedMoEEvents):
       # ... 前置计算逻辑 ...
   
       # 注意：此处逻辑依赖于 moe_comm_type 和 shared_expert_dp_enabled
       moe_comm_type = _EXTRA_CTX.moe_comm_type
       if (
           moe_comm_type in {MoECommType.ALLTOALL, MoECommType.MC2, MoECommType.FUSED_MC2}
           and not shared_expert_dp_enabled()
       ):
           # 在 Eager 模式下，此处会触发 All_Reduce
           shared_out = tensor_model_parallel_all_reduce(shared_out)
       return shared_out
   ```
   
   **分析结论**：在 Graph 编译过程中，上述条件判断或后续算子融合逻辑未能正确保留 `All_Reduce` 通信算子，导致多卡间共享专家的计算结果未被聚合，从而引发精度丢失和输出乱码。

## 根因分析

该问题系 vLLM-Ascend 0.20.2rc1 版本在昇腾 NPU 图编译优化过程中，针对 MOE 架构共享专家（Shared Experts）部分的通信算子遗漏所致。

具体而言，在开启 EP 并行且使用图模式时，图编译过程中未能正确保留并下发共享专家计算后的 `All_Reduce` 操作。这导致各 NPU 卡仅输出了局部专家的结果，而未进行全局加和，使得最终 Hidden States 的数值量级错误，进而导致解码器生成乱码。

## 解决方案

针对此问题，提供以下两种解决方案：

### 方案一：升级版本（推荐）

该问题已在后续版本中修复。建议将 vLLM 升级至 **0.22.0** 或更高版本，以获得完整的 MOE 图编译支持和精度修复。

### 方案二：临时规避措施

若必须使用 0.20.2rc1 版本，可通过调整环境变量强制改变底层通信行为，从而规避此编译遗漏：

在启动服务前，添加以下环境变量：

```bash
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
```

**原理**：该环境变量会改变底层的通信实现方式，强制触发 `All_Reduce` 逻辑的下发，从而保证多卡间结果的正确聚合。

### 其他通用优化建议

在昇腾 NPU 上部署大模型时，若遇到精度或性能问题，可参考以下排查维度：

1. **驱动版本**：建议升级至 CANN 25.2 及以上版本（推荐 25.5.2+）。
2. **特性开关**：尝试关闭 MTP（Multi-Token Prediction）或 `recompute_scheduler_enable`，这些特性在早期版本中可能存在兼容性波动。
3. **接口选择**：优先使用 `chat` 接口而非 `completion` 接口，以获得更稳定的模板处理。
4. **通信配置**：检查 HCCL 日志，若存在通信报错，可尝试关闭 TLS 配置并重启服务。

## 总结

在大规模分布式推理场景中，图编译优化带来的性能提升往往伴随着算子融合与通信调度的复杂性。开发者在遇到精度异常时，应优先通过 **Eager/Graph 模式对比**、**关键层 Tensor Dump 比对** 以及 **算子 Profiling** 来定位缺失的通信或计算步骤。对于 MOE 模型，需特别关注专家并行（EP）和数据并行（DP）交互处的 All-Reduce/All-Gather 操作完整性。

