# DeepSeek模型AIME精度问题定位思路与优化实践

## 背景概述

在大模型服务化部署与推理评测中，精度稳定性与结果一致性是核心指标。在基于MindIE服务化架构进行AIME数据集精度测评时，出现输出Token重复、单Case结果不稳定及整体正确率与基线存在偏差等现象。本文记录了该问题的定位思路、排查过程与优化方案，为同类分布式推理场景提供参考。

## 问题现象

在服务化场景下对AIME数据集进行测评时，主要观察到以下三类现象：

1. **输出Token重复**：部分Case在正常生成一段回答后，出现明显的Token重复现象。
2. **结果波动性大**：整体正确率波动较大，同一Case多次推理的输出结果不一致。
3. **精度未达预期**：平均正确率低于模型论文公开基线。

## 定位与解决过程

### 回答Token重复问题定位

针对输出重复现象，采用"隔离变量、逐层下钻"的策略进行定位。

**Step 1：责任边界确认**

首先验证纯模型推理是否复现该现象。实验表明，纯模型环境下同样存在回答重复问题，因此将定位重心转移至纯模型，以提升排查效率。

**Step 2：Badcase筛选与Dump策略优化**

由于重复现象复现不稳定，且重复起始位置因Case而异，直接全量Dump数据效率较低。通过筛选高概率复现的Badcase，采用"差异点定向Dump"策略，仅提取两次推理中Token ID不一致的位置，大幅降低存储开销。

如下图中第34个Token的两个版本输出ID不一致：

![两次推理中第34个Token的输出ID不一致](../figures/cases/ascend_deepseek_aime_accuracy_localization/token34_output_id_diff.png)

**Step 3：Logits比对与算子定位**

对比第34个Token的Logits发现，两者已无法对齐。向前追溯计算图，定位到MLA算子输出存在微小偏差，余弦相似度未达标：

![MLA算子输出余弦相似度未达标](../figures/cases/ascend_deepseek_aime_accuracy_localization/mla_output_cosine_diff.png)

临时关闭MLA算子后，纯模型重复现象消失，初步确认该算子为精度偏差引入点。

**Step 4：服务化场景特性排查**

将结论验证至服务化场景，发现重复现象依然存在，说明服务化架构引入了额外变量。经确认，服务化场景默认开启"DP逻辑上移"特性，该特性将部分DP并行逻辑迁移至服务化流程中。调整配置，将P节点的DP上移特性关闭后，Token重复现象彻底消除。

### 测评结果正确率波动问题定位

精度波动的本质是推理过程中引入了非确定性随机因素。定位核心在于锁定两次输出不一致的Case，并追踪差异产生的计算节点。

**Step 1：波动Case选取与差异定位**

选取典型错题Case进行双次推理，观测输出Token ID。实验发现，部分Token开始出现输出不对齐：

第一次推理：

![第一次推理的输出Token ID](../figures/cases/ascend_deepseek_aime_accuracy_localization/output_token_ids_first_run.png)

第二次推理：

![第二次推理的输出Token ID](../figures/cases/ascend_deepseek_aime_accuracy_localization/output_token_ids_second_run.png)

**Step 2：Dump策略调整与陪跑数据过滤**

使用Dump工具执行1次Prefill +多次Decode。发现P节点Tensor正常Dump，但D节点所有Dump的Tensor完全相同。进一步打印日志发现，D节点大量输入Tensor与输出Logits一致，但实际生成Token不同。

经确认，D节点启动初期存在"陪跑数据"阶段，需等待P节点计算完成并下发KVCache。直接使用`--execute-range`捕获的实为陪跑数据。

**优化方案**：优先Dump Logits，仅在Logits比对异常时再Dump算子Tensor，并调大`--execute-range`起始值。通过判断`model_inputs`中`context_length`大小过滤陪跑数据（`context_length > 1`即为有效推理数据）：

![通过context_length过滤陪跑数据](../figures/cases/ascend_deepseek_aime_accuracy_localization/warmup_data_filter.png)

修改`mindie_llm/text_generator/plugins/plugin_manager.py`实现Logits定向捕获：

![修改plugin_manager.py实现Logits定向捕获](../figures/cases/ascend_deepseek_aime_accuracy_localization/logits_capture_plugin_code.png)

在开启确定性计算+单BS条件下，期望两次Logits完全一致。

**Step 3：Prefill阶段Logits比对**

比对Prefill阶段Logits，发现余弦相似度存在明显偏差，需继续向前排查：

![Prefill阶段Logits余弦相似度偏差](../figures/cases/ascend_deepseek_aime_accuracy_localization/prefill_logits_cosine_diff.png)

**Step 4：二分定位与通信后端优化**

采用二分法向前排查，定位至`ReduceScatter`算子。输入精度正常，但输出精度不达标，怀疑该算子存在随机性：

输入精度：

![ReduceScatter算子输入精度正常](../figures/cases/ascend_deepseek_aime_accuracy_localization/reduce_scatter_input_precision.png)

输出精度：

![ReduceScatter算子输出精度不达标](../figures/cases/ascend_deepseek_aime_accuracy_localization/reduce_scatter_output_precision.png)

经确认，`ReduceScatter`算子在HCCL后端支持确定性计算，而在LCCL后端暂不支持确定性计算。将通信Backend切换为HCCL后，多次请求输出完全一致，精度波动问题得到解决。

**Step 5：并行策略影响验证**

进一步验证发现，纯模型在某些并行策略配置下无`ReduceScatter`算子，精度稳定；而当调整为其他并行策略时，纯模型同样出现精度波动。两种并行策略的算子差异如下：

`ep_level=1, dp=4, tp=8, moe_tp=1, moe_ep=32`

![ep_level=1并行策略下的算子差异](../figures/cases/ascend_deepseek_aime_accuracy_localization/parallel_ops_ep_level_1.png)

`ep_level=2, dp=32, tp=1, moe_tp=1, moe_ep=32`

![ep_level=2并行策略下的算子差异](../figures/cases/ascend_deepseek_aime_accuracy_localization/parallel_ops_ep_level_2.png)

## 总结与建议

本次精度问题的定位与解决过程，核心在于精准识别分布式推理架构中的非确定性因素，并通过配置优化与通信后端适配保障计算一致性。针对类似服务化部署场景，提出以下建议：

1. **算子精度对齐**：在复杂并行策略下，建议优先通过Logits定向Dump与余弦相似度比对快速定位偏差算子，避免全量Dump带来的性能损耗。
2. **确定性计算配置**：开启确定性计算（Deterministic）时，需严格核对通信Backend（推荐HCCL）与并行策略（DP/TP/EP划分），确保底层算子完全支持确定性执行路径。
3. **服务化特性调优**：服务化场景的DP逻辑上移等特性需与底层算子精度特性充分对齐，建议在精度敏感场景下关闭非必要的逻辑迁移配置，或进行专项验证。
4. **陪跑数据过滤**：PD分离架构中需合理设置Dump执行范围，结合`context_length`等特征过滤初始化阶段的陪跑数据，确保抓取有效推理状态。
