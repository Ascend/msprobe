# 基于昇腾的 Qwen3-Embedding 输出不一致：Prefix Caching 特性定位与解决

本文档介绍基于昇腾的Qwen3-Embedding输出不一致问题，记录从多case请求输出差异到定位Prefix Caching下Pooling Model调用不支持KV Cache的Attention API的过程与修复方案，适用于在vLLM-Ascend上部署Qwen3-Embedding模型的开发者。

## 背景概述

在 vLLM-Ascend 推理框架中，Qwen3-Embedding 模型的向量输出一致性是检索与语义匹配场景的关键。部署该模型时发现，开启 Prefix Caching 后，同一条请求包含多个 case 的情况下，部分 case 的输出与基准输出存在明显差异。本文记录了该问题的定位与修复过程，为类似场景提供参考。

## 一、问题描述

（1）在 Atlas 800I A2 机器上使用 vLLM-Ascend 0.15.0RC1 部署 Qwen3-Embedding-8B 模型，设置 dimensions 为 1024 时，输出与基准输出差异明显。

（2）curl 请求中包含多个 case 的情况下，部分 case 的输出与基准输出差异明显；但单独发送问题 case 时，输出与基准输出一致。

![多case请求中问题case的embedding输出与基准输出差异比对，数值明显不一致](../figures/cases/ascend_qwen3_embedding_prefix_caching_inconsistency/embedding_output_diff.png)

服务启动命令如下：

```bash
exec vllm serve Qwen3-Embedding-8B --runner pooling --port 8000 --hf-overrides '{"is_matryoshka": true, "matryoshka_dimensions": [32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 4096]}' --host 0.0.0.0 --served-model-name Qwen3-Embedding-8B-VLLM
```

请求发送命令如下：

```bash
curl http://0.0.0.0:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": [
        "人工智能技术的发展正在深刻改变着人类的生产和生活方式。从医疗领域的智能诊断系统，能够快速分析医学影像并辅助医生做出更精准的判断，到交通领域的自动驾驶技术，通过传感器和算法实现车辆的自主导航与避障，再到教育领域的个性化学习平台，根据学生的学习进度和薄弱环节推送定制化的学习内容，人工智能已经渗透到了社会的方方面面。随着大模型技术的突破，自然语言处理、计算机视觉等领域的能力得到了指数级提升，未来人工智能还将在更多前沿领域发挥重要作用，比如气候变化预测、新药研发等。",
    "数据中心作为数字经济的核心基础设施，承担着数据存储、计算和传输的关键任务。随着云计算、大数据、人工智能等技术的快速发展，全球数据中心的建设规模持续扩大，算力需求也呈现出爆发式增长。为了满足日益增长的算力需求，数据中心不断向绿色化、集约化、智能化方向转型，采用液冷散热、可再生能源供电等技术降低能耗，同时通过智能管理系统实现资源的动态调度和优化配置。数据中心的安全与稳定运行同样至关重要，需要建立完善的灾备体系和网络安全防护机制，防范各类网络攻击和硬件故障带来的风险。",
    "深度学习是机器学习的一个重要分支，其核心思想是通过构建多层神经网络来模拟人类大脑的神经元连接方式，从而实现对复杂数据的特征提取和模式识别。深度学习模型通常包含输入层、隐藏层和输出层，隐藏层的层数和神经元数量决定了模型的复杂度和拟合能力。常见的深度学习架构包括卷积神经网络（CNN）、循环神经网络（RNN）、Transformer等，其中Transformer架构凭借其自注意力机制，在自然语言处理领域取得了革命性的突破，成为了大语言模型的基础架构。深度学习的训练过程需要大量的标注数据和强大的算力支持，因此数据质量和算力资源是影响模型性能的关键因素。",
    "开源软件在现代信息技术发展中扮演着不可或缺的角色，它以开放、协作、共享的理念，为全球开发者提供了免费使用和修改的软件源代码。开源社区汇聚了来自世界各地的开发者，他们通过协作的方式共同完善软件功能、修复漏洞，推动技术的快速迭代和创新。许多主流的技术框架和工具都是开源的，比如人工智能领域的TensorFlow、PyTorch，大数据领域的Hadoop、Spark，云计算领域的Kubernetes等。开源软件不仅降低了企业的研发成本，还促进了技术的普及和推广，为数字经济的发展注入了强大动力。",
    "量子计算是一种基于量子力学原理的新型计算方式，它利用量子比特的叠加态和纠缠特性，能够实现对海量数据的并行计算，其计算速度远超传统的经典计算机。量子计算在密码学、材料科学、药物研发等领域具有巨大的应用潜力，比如可以快速破解现有的加密算法，加速新材料的设计和研发进程，模拟复杂的分子结构以辅助新药的开发。目前量子计算仍处于发展的早期阶段，面临着量子比特稳定性差、纠错难度大等技术挑战，但是随着科研人员的不断探索和技术的突破，量子计算有望在未来几十年内实现商业化应用，开启计算领域的新纪元。",
    "物联网技术通过将各种智能设备、传感器与互联网连接起来，实现了物与物、物与人之间的信息交换和智能控制。物联网的应用场景十分广泛，在智能家居领域，用户可以通过手机APP远程控制家中的灯光、空调、安防设备等；在工业领域，物联网可以实现设备的远程监控和预测性维护，提高生产效率和设备利用率；在农业领域，物联网传感器可以实时监测土壤墒情、气象数据等，帮助农民实现精准灌溉和施肥。随着5G技术的普及，物联网设备的连接速度和稳定性得到了显著提升，未来物联网将与人工智能、大数据等技术深度融合，构建更加智能的社会生态系统。"
    ],
    "dimensions": 1024
  }' | python -m json.tool > vllm-1024-昇腾.json
```

response 示例如下（仅截取部分 embedding 维度）：

```json
{"id":"embd-85f984985e780467","object":"list","created":1773715833,"model":"Qwen3-Embedding-8B-VLLM","data":[{"index":0,"object":"embedding","embedding":[-0.11177749186754227,0.0645611360669136,-0.230300173163414,-0.14839425683021545,0.43940117955207825,-0.1618846356868744,-0.10599589347839355,-0.1474306583404541,-0.0025294474326074123,0.03300326690077782,0.0013400049647316337,0.03517136722803116,0.14453986287117004,0.13297666609287262,0.0929873064160347,0.30449730157852173,-0.05107074975967407,-0.04288015887141228,-0.1455034613609314,-0.32569649815559387,-0.26595333218574524,0.024451326578855515,-0.08238772302865982,0.09539631009101868,-0.08527851849794388,-0.1233406811952591,0.03493046760559082,-0.302570104598999,0.3738764226436615,-0.09250550717115402,-0.1435762643814087,0.1031050980091095]},{"index":1,"object":"embedding","embedding":[0.21414244174957275,0.02759142965078354,-0.1984935700893402,-0.021826056763529778,0.1910809427499771,0.008287724107503891,-0.1276618391275406,-0.001126049435697496,0.2948576509952545,0.011530746705830097,0.035209957510232925,-0.1943754404783249,-0.10871846973896027,0.13836896419525146,0.42499035596847534,0.04200486093759537,-0.1482524573802948,0.15813595056533813,-0.058477357029914856,-0.207553431391716,0.2536764144897461,-0.07618528604507446,-0.07659710198640823,-0.07577347755432129,-0.12189646065235138,0.22567318379878998,0.00471010385081172,-0.1869628131389618,0.2223786860704422,-0.31627190113067627,-0.30638840794593263,0.042622581124305725]}],"usage":{"prompt_tokens":788,"total_tokens":788,"completion_tokens":0,"prompt_tokens_details":null}}
```

## 二、定位环境

试验发现，在 0.13.0 版本的 vLLM-Ascend 上也存在同样的问题，且现象一致。实际定位环境如下：

```bash
NPU: Atlas 800I A2
CANN: 8.3.RC2
vllm_ascend: 0.13.0rc1
```

## 三、定位过程

### 3.1 eager 模式验证

使能 eager 模式，问题依然存在，排除 AclGraph 相关问题。为便于调试，基于 eager 模式进行定位。

### 3.2 batch 信息获取

根据问题描述，只有多 case 场景才会出现该问题。与一般并发请求场景不同，此处为一条请求中包含多个 case，不确定是否存在随机动态 batch 情况。因此在代码中插入调度结果的打印，获取 batch 信息。

连续两次请求的 batch 信息如下：

```bash
## 第一次请求
(EngineCore_DP0 pid=6085) scheduler_output: {'embd-838670b330dd63b6-0': 121, 'embd-838670b330dd63b6-1': 126}
(EngineCore_DP0 pid=6085) scheduler_output: {'embd-838670b330dd63b6-2': 150, 'embd-838670b330dd63b6-3': 120, 'embd-838670b330dd63b6-4': 137, 'embd-838670b330dd63b6-5': 138}
## 第二次请求
(EngineCore_DP0 pid=6085) scheduler_output: {'embd-bcbd1bbb722d0d28-0': 121}
(EngineCore_DP0 pid=6085) scheduler_output: {'embd-bcbd1bbb722d0d28-1': 126, 'embd-bcbd1bbb722d0d28-2': 22, 'embd-bcbd1bbb722d0d28-3': 120, 'embd-bcbd1bbb722d0d28-4': 9, 'embd-bcbd1bbb722d0d28-5': 10}
```

对比两次请求的 embedding 输出相似度（dimensions 为 32）可以发现：

（1）确实存在与并发请求一样的随机动态 batch 情况。

（2）两次请求间，部分 case 的调度 token 数不同；调度 token 数不同的 case，两次输出结果差异明显，且恰好为发现的问题 case。

### 3.3 Prefix Caching 特性验证

目前 vLLM-Ascend 中最可能导致两次相同 prompt 的请求间调度 token 数不同的特性为 Prefix Caching。于是关闭 Prefix Caching 特性重复以上实验，验证问题是否由该特性造成。

关闭 Prefix Caching 特性的服务启动命令如下：

```bash
exec vllm serve Qwen3-Embedding-8B --runner pooling --port 8000 --hf-overrides '{"is_matryoshka": true, "matryoshka_dimensions": [32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 4096]}' --host 0.0.0.0 --served-model-name Qwen3-Embedding-8B-VLLM --enforce-eager --no-enable-prefix-caching
```

验证结果显示，关闭 Prefix Caching 特性后，两次请求间所有 case 的输出均完全一致。

在原始环境上关闭 Prefix Caching 特性后再进行精度测试，问题消失，昇腾 NPU 输出与基准输出一致。

### 3.4 单 case 用例复现

根据“是 Prefix Caching 特性导致精度问题”的结论，单 case 应也能复现问题，而非仅在多 case 时才存在精度问题。

打开 Prefix Caching 特性，使用 case 4 进行测试，发现 case 4 的两次输出也不相同。后确认最初仅用单 case 的第一次输出结果与基准输出结果进行比对，第二次输出结果实际上也存在差异。

因此，使用以下单 case 定位 Prefix Caching 特性问题。

### 3.5 精度数据采集与比对

需要采集、比对第一次请求和第二次请求的精度数据。然而由于 Prefix Caching 会导致两次请求的调度 token 数不同，当前 msProbe 工具采集到的两次 dump 数据的 shape 不一致，无法直接比对。

第 1、2 次请求的调度结果如下：

```bash
## 第一次请求
(EngineCore_DP0 pid=8354) scheduler_output: {'embd-a080af50a1675522-0': 137}
## 第二次请求
(EngineCore_DP0 pid=8354) scheduler_output: {'embd-bd177900f67be088-0': 9}
```

使用当前 msProbe 工具得到的 dump 数据如下：

![两次请求dump数据的shape对比，第一次调度137个token、第二次9个token导致shape不一致](../figures/cases/ascend_qwen3_embedding_prefix_caching_inconsistency/dump_shape_mismatch.png)

根据 Prefix Caching 的基本实现原理可知，第二次请求之所以只需要调度 9 个 token，是因为 token 0 ~ token 127（blocksize 为 128）的 KV Cache 在处理第一次请求时已被缓存，处理第二次请求时只需计算 token 128 ~ token 136 的 KV 值。

因此，理论上第二次请求的 hidden states 应与第一次请求的 hidden states[-9:] 相同。基于这个前提，可以对第一次请求调度的 137 个 token 进行切分，dump 后 9 个 token 的精度数据。详细操作可参考 [slice参数配置说明](https://gitcode.com/Ascend/msprobe/blob/master/docs/zh/user_guide/dump/config_json_introduct.md#slice%E5%8F%82%E6%95%B0%E9%85%8D%E7%BD%AE%E8%AF%B4%E6%98%8E)。

重新采集到的第一、第二次请求 dump 数据的比对结果如下：

![切分后两次请求dump精度比对结果，首个精度不对齐点为NPU._npu_reshape_and_cache.0](../figures/cases/ascend_qwen3_embedding_prefix_caching_inconsistency/dump_compare_after_slice.png)

从比对结果中可以看到第一个精度不对齐点为 `NPU._npu_reshape_and_cache.0`。该 API 用于将 key、value 写入提前分配好的 KV Cache 中，其关键输入 key、value 相同、Cache 信息不同，而两次请求 Cache 信息不同属于正常表现，所以暂时跳过该 API。

下一个精度没对齐的 API 为 `NPU.npu_fusion_attention.0`。它的 output.0 代表最终的 attention_out，而理论上两次请求的 attention_out 应该相同。

观察 `NPU.npu_fusion_attention.0` 的输入，发现所有入参中仅 `actual_seq_qlen`、`actual_seq_kvlen` 不同，分别是 137、9，即请求的调度 token 数，说明 `NPU.npu_fusion_attention.0` 在计算时没有使用到 KV Cache。这一点也可由没有与 KV Cache 有关的入参得到验证。这表明在计算 Attention 时，该 API 把第二次请求当成了 prompt 只有 9 个 token 的完全独立的新请求，没有使用 Prefix Caching 缓存的前 128 个 token 的 KV Cache，这样得到的 Attention 输出自然是错误的。

至此可以猜测，代码中错误使用了不支持传入 KV Cache 的 Attention 计算 API，属于代码逻辑问题，而非算子精度问题。

### 3.6 代码排查

从 dump 输出文件中的 stack.json 找到 `NPU.npu_fusion_attention.0` 的调用栈信息如下：

```text
"File /workspace/msprobe/python/msprobe/core/dump/api_dump/api_registry.py, line 95, in api_function, \n return api_instance(*args, **kwargs)",
   "File /vllm-workspace/vllm-ascend/vllm_ascend/attention/attention_v1.py, line 588, in _forward_encoder_attention, \n return torch_npu.npu_fusion_attention(",
   "File /vllm-workspace/vllm-ascend/vllm_ascend/attention/attention_v1.py, line 709, in forward, \n attn_output = self._forward_encoder_attention(",
   "File /vllm-workspace/vllm/vllm/attention/layer.py, line 863, in unified_attention_with_output, \n self.impl.forward(",
   "File /vllm-workspace/vllm/vllm/attention/utils/kv_transfer_utils.py, line 39, in wrapper, \n return func(*args, **kwargs)",
   "File /usr/local/python3.11.13/lib/python3.11/site-packages/torch/_ops.py, line 1243, in __call__, \n return self._op(*args, **kwargs)",
   "File /vllm-workspace/vllm/vllm/attention/layer.py, line 347, in forward, \n torch.ops.vllm.unified_attention_with_output(",
   "File /usr/local/python3.11.13/lib/python3.11/site-packages/torch/nn/modules/module.py, line 1827, in inner, \n result = forward_call(*args, **kwargs)",
   "File /usr/local/python3.11.13/lib/python3.11/site-packages/torch/nn/modules/module.py, line 1879, in _call_impl, \n return inner()",
   "File /usr/local/python3.11.13/lib/python3.11/site-packages/torch/nn/modules/module.py, line 1773, in _wrapped_call_impl, \n return self._call_impl(*args, **kwargs)",
   "File /vllm-workspace/vllm/vllm/model_executor/models/qwen3.py, line 152, in forward, \n attn_output = self.attn(q, k, v)",
```

可以看到 `NPU.npu_fusion_attention` 在方法 `_forward_encoder_attention` 中调用，该方法在 `AscendAttentionBackendImpl` 类的 forward 方法中调用。

![attention_v1.py中AscendAttentionBackendImpl.forward方法代码，可见_forward_encoder_attention的调用位置](../figures/cases/ascend_qwen3_embedding_prefix_caching_inconsistency/attention_backend_forward_code.png)

![forward方法中Pooling Model分支判断代码，model_runner_type为pooling时调用_forward_encoder_attention](../figures/cases/ascend_qwen3_embedding_prefix_caching_inconsistency/pooling_model_special_handling_code.png)

发现 `AscendAttentionBackendImpl.forward` 方法中对 Pooling Model 做了特殊处理：只有 Pooling Model 通过 `self._forward_encoder_attention` 计算 Attention，其余模型都调用 `self.forward_impl` 方法。

再看 `self.forward_impl` 方法代码，该方法调用 `torch_npu.npu_fused_infer_attention_score` API 计算 Attention，且入参中包含完整的 KV Cache 信息，即结合之前 token 计算当前 token 的 Attention，这才是预期的 Attention 计算方法。

![self.forward_impl方法代码，调用torch_npu.npu_fused_infer_attention_score并传入完整KV Cache](../figures/cases/ascend_qwen3_embedding_prefix_caching_inconsistency/forward_impl_code.png)

于是猜测，统一 Attention 计算流程后可以解决上述精度问题。

代码修改如下：

```python
## vllm_ascend\attention\attention_v1.py, line 708
## ...
def forward(
    self,
    layer: AttentionLayer,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: Tuple[torch.Tensor],
    attn_metadata: AscendMetadata,
    output: Optional[torch.Tensor] = None,
    output_scale: Optional[torch.Tensor] = None,
    output_block_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # ...
    # pooling model branch
    # if attn_metadata.model_runner_type == "pooling":
    if False and attn_metadata.model_runner_type == "pooling":
        attn_output = self._forward_encoder_attention(
            query, key, value, attn_metadata, output)
        output[:num_tokens] = attn_output[:num_tokens]
        return output
    output = self.forward_impl(query, key, value, kv_cache, attn_metadata,
                               output)
    return output
```

代码修改后，第二次请求输出与第一次请求输出完全一致，精度问题得以解决。

## 四、问题根因

当前 vLLM-Ascend 仓的 Attention 计算逻辑为：Pooling Model 的 Attention 计算调用不使用 KV Cache 的 `torch_npu.npu_fusion_attention` API，而一般 LLM 模型使用 `torch_npu.npu_fused_infer_attention_score` API。

## 五、解决方案

统一 Pooling Model 与其他类型模型的 Attention 计算流程，允许其使用 KV Cache。修复 PR 已于 2026 年 3 月 8 日合入，建议使用 v0.18.0 及更新版本的 vLLM-Ascend。

## 六、经验总结

调度结果实际上也是模型推理输入的一部分，定位精度问题时应将这部分信息考虑在内。

