# GLM-5.1 模型在昇腾 NPU 图模式下的推理输出乱码问题排查与解决方案

## 一、背景概述

在 Atlas 800I A2 环境上，基于 vLLM Ascend 0.20.2rc1，以双机混部形态部署 GLM-5.1 模型，在启用专家并行（EP）的同时叠加图模式编译后，推理输出出现乱码，属于该叠加场景下的精度一致性问题。经并行参数、运行模式、精度数据与算子执行流逐层定位，最终确认为图模式路径下缺失 MOE 共享专家的 AllReduce 规约通信。本文记录了该问题的完整排查与修复过程，为同类大模型推理部署提供参考。具体表现如下：

```text
# prompt 内容
Answer the following multiple choice question. The last line of your response should be of the following format: \"ANSWER: [LETTER]\" (without quotes) where [LETTER] is one of A,B,C,D. Think step by step before answering.\n\ntrans-cinnamaldehyde was treated with methylmagnesium bromide, forming product 1.\n\n1 was treated with pyridinium chlorochromate, forming product 2.\n\n3 was treated with (dimethyl(oxo)-l6-sulfaneylidene)methane in DMSO at elevated temperature, forming product 3.\n\nhow many carbon atoms are there in product 3?\n\nA) 11\nB) 14\nC) 10\nD) 12
```

```text
# response 内容
_httpsEREERE TSREREEREerosEREenta TSREREEREEREarb SagaERE TSR_TS WireEREERE_TSEREEREEREriot_httpsERE_TSirosEREERE_TS_mm Triangle turret turquoise圃……
```

推理服务部署脚本如下：

```bash
# 主节点部署脚本
#!/bin/bash
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD
export HCCL_IF_IP=xxx.xxx.xxx.xxx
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

nohup vllm serve xxx/GLM-5.1-w8a8 
--host 0.0.0.0 
--port 8902 
--data-parallel-size 2 
--data-parallel-size-local 1 
--data-parallel-start-rank 0 
--data-parallel-address xxx.xxx.xxx.xxx 
--data-parallel-rpc-port 13389 
--tensor-parallel-size 8 
--quantization ascend 
--seed 1024 
--served-model-name glm-5.1 
--enable-expert-parallel 
--max-num-seqs 16 
--max-model-len 65536 
--max-num-batched-tokens 4096 
--trust-remote-code 
--gpu-memory-utilization 0.95 
--enable-chunked-prefill 
--enable-prefix-caching 
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' 
--additional-config '{"fuse_muls_add":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":true}}'
```

```bash
# 从节点部署脚本
#!/bin/bash
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD
export HCCL_IF_IP=xxx.xxx.xxx.xxx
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

nohup vllm serve xxx/GLM-5.1-w8a8 
--host xxx.xxx.xxx.xxx 
--port 8902 
--headless 
--data-parallel-size 2 
--data-parallel-size-local 1 
--data-parallel-start-rank 1 
--data-parallel-address xxx.xxx.xxx.xxx 
--data-parallel-rpc-port 13389 
--tensor-parallel-size 8 
--quantization ascend 
--seed 1024 
--served-model-name glm-5.1 
--enable-expert-parallel 
--max-num-seqs 16 
--max-model-len 65536 
--max-num-batched-tokens 4096 
--trust-remote-code 
--gpu-memory-utilization 0.95 
--enable-chunked-prefill 
--enable-prefix-caching 
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' 
--additional-config '{"fuse_muls_add":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":true}}'
```

## 二、环境信息

```text
机器设备：Atlas 800I A2
vllm_ascend：0.20.2rc1
部署形态：双机混部
并行配置：DP2TP8EP16
```

## 三、定位过程

### 3.1 并行参数验证

部署脚本中去掉 `--enable-expert-parallel` 关闭 EP 并行后，模型输出恢复正常，说明问题与 MOE 模块相关。正常回复如下：

```text
To determine the number of carbon atoms in product 3, let's analyze the reaction sequence step by step. ……
```

### 3.2 eager 模式验证

开启 EP 并行，将模型运行模式由图模式改为 eager 模式后，模型输出恢复正常，说明问题与图模式相关。

### 3.3 精度数据采集与比对

使用 msProbe 工具分别 dump eager 模式与图模式下的精度数据并进行比对，结果如下：

![](../figures/cases/ascend_glm5_1_graph_mode_garbled_output_fix/msprobe_dump_compare_result.png)

从比对结果可以看出，首个明显差异点为 layer3 **MOE 模块的输出**，这与 3.1 节的验证结论一致。

进一步观察 layer3 MOE 模块的 dump 数据，发现 eager 模式下的 Tensor 数值约比图模式大了一个数量级，且与 EP 并行数相当。因此推测图模式下各卡的 MOE 输出可能**未进行 AllReduce 规约通信**。

![](../figures/cases/ascend_glm5_1_graph_mode_garbled_output_fix/layer3_moe_dump_diff.png)

### 3.4 算子执行流采集

为验证上述推测，使用 PyTorch Profiler 分别采集 eager 模式与图模式下的底层算子执行流，发现 eager 模式下共享专家计算后会执行 all_reduce 算子，而图模式中没有，推测得到验证。

![](../figures/cases/ascend_glm5_1_graph_mode_garbled_output_fix/profiler_eager_op_stream.png)
![](../figures/cases/ascend_glm5_1_graph_mode_garbled_output_fix/profiler_graph_op_stream.png)

进一步在 profiling 数据中查看 eager 模式下 all_reduce 算子的堆栈信息，对应调用代码片段如下：

```python
def _forward_shared_experts(self, hidden_states: torch.Tensor, fused_moe_evts: FusedMoEEvents):
    if self._shared_experts is None:
        return None
    # ......

    # NOTE: This is exactly the opposite of
    # `maybe_all_reduce_tensor_model_parallel`
    moe_comm_type = _EXTRA_CTX.moe_comm_type
    if (
        moe_comm_type in {MoECommType.ALLTOALL, MoECommType.MC2, MoECommType.FUSED_MC2}
        and not shared_expert_dp_enabled()
    ):
        shared_out = tensor_model_parallel_all_reduce(shared_out)
    return shared_out
```

从代码中可以看出，**all_reduce 算子需要满足一定条件才会执行**。

## 四、问题根因

在 vLLM Ascend 0.20.2rc1 的图模式编译路径下，MOE 共享专家的输出未执行 AllReduce 加和通信，导致共享专家计算结果未能跨卡汇聚，进而表现为推理输出乱码。

## 五、解决方案

在 vLLM Ascend 图模式编译路径下补充 MOE 共享专家的 AllReduce 通信操作，修复 PR 为 [#10557](https://github.com/vllm-project/vllm-ascend/pull/10557)。

**注意**：该修复在 vLLM Ascend v0.22.1rc1 及之后版本中生效。
