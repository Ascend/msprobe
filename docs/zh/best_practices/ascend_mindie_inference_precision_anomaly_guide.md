# MindIE大模型推理精度异常定位实战指南

## 概述与背景

在大模型推理服务化部署过程中，精度一致性是保障业务效果的核心指标。尤其在启用大EP（Expert Parallel）架构的场景下，通信拓扑复杂、算子融合度高，微小的数值偏差可能在多层传递后放大，导致输出结果偏离预期。为高效定位精度异常根因，开发者需建立系统化的排查链路。本文结合实际排查经验，总结了一套基于Dump工具的分层定界方法，通过"外层定层、内层定算子"的策略，快速收敛精度问题范围，提升排查效率。

## 核心排查策略：分层定界与动态Dump

精度问题定位的核心在于控制数据规模与IO开销。直接全量Dump不仅耗时且难以分析，因此推荐采用**分层采集、动态启停**的策略：

1. **外层采集**：优先Dump模型首层及各Layer的Tensor输出，通过指标比对快速定位异常发生的Layer范围。
2. **内层采集**：锁定异常Layer后，针对性采集该层内部算子数据，进一步收敛至具体算子。
3. **动态控制**：利用配置文件实现Dump的按需启停，避免无效数据落盘。

### 工具配置与数据采集规范

**1. 基础配置修改**

修改`boot_helper/boot.sh`脚本中的Dump配置，根据排查阶段调整Dump层级范围。因Dump成本较高，初始配置建议仅开启首层或浅层Layer的采集。

**2. 动态启停与数据采集**

Dump行为由`atb_dump_config.json`控制（默认关闭）。标准操作流程如下：

1. 启动MindIE服务，发送测试请求验证服务正常。
2. 修改`atb_dump_config.json`，将`"dump_enable": "false"`更改为`"dump_enable": "true"`。
3. 工具默认每5秒轮询配置文件，修改后约5秒Dump自动生效。此时发送目标请求触发推理。
4. 观测推理返回：当首个Token生成后，表明Prefill阶段执行完毕。因数据落盘存在IO延迟，建议等待第二个Token生成后，再次修改配置文件将`"dump_enable"`改回`"false"`停止采集。

Dump数据按三级目录组织：`model`（模型拓扑）→ `layer`（Layer拓扑）→ `tensor`（实际数据）。
---

## 场景一：Prefill阶段精度异常定位

### 现象分析

正常环境与异常环境推理结果对比如下：

正常环境输出：`[" thinking", "\n", "Okey "]`

异常环境输出：`["abad", "676", "...["]`

两者首个Token即出现显著差异，初步判定精度异常发生在**Prefill阶段**。

### 外层比对：定界问题层

1. 分别在正常与异常环境下执行上述Dump流程，保存数据目录标记为`dump_normal`与`dump_error`。
2. 使用`msit llm compare`功能进行外层数据比对（详细用法参考：[工具-大模型精度比对](https://gitcode.com/Ascend/msit/blob/26.0.0/msit/docs/llm/%E5%B7%A5%E5%85%B7-%E5%A4%A7%E6%A8%A1%E5%9E%8B%E7%B2%BE%E5%BA%A6%E6%AF%94%E5%AF%B9.md)）。
3. 实际比对仅需关注P（Prefill）节点数据。交叉比对后生成外层分析结果：通过Cosine相似度等指标发现，前4层输出Cos值均接近基准（偏差可忽略），而**第5层Prefill输出Cos值明显劣化，偏差幅度达到一个数量级**。由此定界：问题大概率位于第5层内部算子。

![](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/prefill_layer5_cos_degrade.png)

### 内层比对：锁定问题算子

1. 修改`boot_helper/boot.sh`，将采集范围扩展至0~5层，重新执行Dump流程，获取内层数据`dump_inner_normal`与`dump_inner_error`。
2. 使用相同比对命令分析内层数据，重点关注Cos值显著下降的节点。排查过程中会识别出以下疑似点：

- **疑点1：`19_ReshapeAndCacheOperation`**
  
  输出Cos值较低，但上下游节点Cos均为基准值。经分析，该节点为KV Cache首次申请阶段，数据含随机初始化值，属正常现象，可忽略。
  
  ![](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/suspect1_reshape_and_cache.png)
- **疑点2：`42_RingMLAOperation`**
  
  Cos相似度为基准值，仅存在极小最大相对误差。结合算子特性，该误差处于已知精度容差范围内，可忽略。
  
  ![](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/suspect2_ring_mla.png)
- **疑点3：`5_Prefill_layer/8_SparseMoe/9_DynamicEpMoE/0_MoeMlp/6_integrated_gmm`**
  
  上游节点Cos为基准值，该节点输出Cos明显下降，下降趋势明显，确认为精度异常根因。
  
  ![](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/suspect3_integrated_gmm.png)

---

## 场景二：Decode阶段精度异常定位

### 现象分析

正常环境与异常环境推理结果对比如下：

正常环境输出：`[" thinking", "\n", "Okey "]`

异常环境输出：`[" thinking", "676", "...["]`

首个Token输出一致，从第二个Token开始发散。初步判定精度异常发生在**Decode阶段**。

### 外层比对：处理陪跑数据与Batch过滤

1. 同样获取`dump_normal`与`dump_error`数据。
2. 使用`msit llm compare`比对D（Decode）节点数据。此场景下D节点包含多份数据，其中部分为系统并行生成的陪跑请求数据。

- **陪跑数据识别**：陪跑数据的输入长度与实际业务请求不同。可通过解析`2_Decoder_layer`第95个输入Tensor（表示请求输入长度）进行区分。解析接口参考：[API-读取和保存接口](https://gitcode.com/Ascend/msit/blob/master/msit/docs/llm/API-%E8%AF%BB%E5%8F%96%E5%92%8C%E4%BF%9D%E5%AD%98%E6%8E%A5%E5%8F%A3.md)。
- 解析结果显示，首个目录中的Tensor值（真实请求）与其他三份数据（陪跑数据）差异明显。需剔除陪跑数据，仅保留真实请求所在目录进行比对。
  
  ![](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/warmup_data_identification.png)

3. **Batch扩容干扰处理**：首次Decode操作会为后续请求预分配KV Cache空间，导致输入层Batch Size从1扩展为2。该冗余占位数据会干扰Cos比对结果。

- 验证方案：先比对两次正常场景数据，若未处理Batch扩容，首层Cos即出现较大偏差，不符合预期。
- 解决方案：针对此场景对比对工具进行适配，仅提取Batch维度第一个数据参与计算。
- 适配后，两次正常数据Cos值均稳定在接近基准的水平，验证方案有效性。
  
  ![](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/batch_expansion_adaptation.png)

4. 正常与异常数据比对结果：前4个Decoder Layer输出正常，**第5个Decoder Layer输出Cos值明显劣化（由接近基准骤降至偏差幅度达一个数量级）**，定界异常层。

![](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/decode_layer5_cos_degrade.png)

### 内层比对：定位核心算子

1. 修改配置采集0~5层内层数据，获取`dump_inner_normal`与`dump_inner_error`。
2. 执行内层比对，聚焦Cos值异常节点。分析发现：

- 打开`7_DynamicEpMoE`层数据，内部结构包含`dispatch`与`combine`算子，与MoE路由分发特性完全吻合，确认为精度异常核心区域。
  
  ![](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/dynamic_ep_moe_structure.png)
  
  ![image](../figures/cases/ascend_mindie_inference_precision_anomaly_guide/dynamic_ep_moe_inner_detail.png)

---

## 总结与最佳实践

1. **分层定界，降本增效**：严格遵循"外层定层 → 内层定算子"的排查路径，避免全量Dump带来的存储与计算开销。
2. **动态启停，精准控制**：利用配置文件轮询机制实现Dump的按需开启与关闭，确保数据捕获与推理阶段严格对齐。
3. **合理过滤干扰数据**：Decode阶段需特别注意Batch扩容、陪跑请求等系统行为对比对指标的干扰，必要时通过脚本过滤或工具适配保障分析准确性。
4. **结合算子特性综合研判**：排查过程中需区分"随机初始化噪声"、"已知精度容差"与"真实精度劣化"，避免误判。通过上下游Cos值联动分析，可快速收敛根因。
