# DeepSeek-R1 MLA 算子精度问题定位（昇腾 NPU）

## 一、问题背景

某个 **CANN 版本**在 **PD 分离大 EP 场景**的 **gsm8k 数据集**评测上出现精度掉点（PD 分离即 Prefill/Decode 分离，EP 即专家并行）：

```text
评测精度明显低于上一版本基线
```

> 说明：定位过程中确认新版本相对上一版本存在算子级数值差异，具体版本差异请以发布信息为准。

---

## 二、定位过程

### 2.1 二分版本定位

- **上一版本精度达标**，因此排查两个版本之间合入的 PR；
- 这期间的 PR 数量较少，确认与 MLA 算子优化 PR 的变更相关；
- 但该 PR **代码改动量较大**，且 **MLA 单算子的精度测试能够达标**，因此通过**走读代码定位难度大**，优先考虑**正向 dump tensor 定位**。

### 2.2 正向定位

#### 定位思路

> 正向定位思路：通过挑选 bad case，找出**结果中第一个不同的 token 位置**，dump 该位置的 tensor 进行对比，从而确认引入精度问题的具体算子，并将该算子**输入输出给到算子同事**进行定位解决。

由于服务化和 PD 分离场景下 dump tensor 难度较大，暂时也没有成功案例，**优先采用纯模型 dump**。

#### 数据采集

1. 分别用精度正常和精度劣化的版本跑全量数据集，确认存在精度劣化问题，并收集结果文件；
2. 对比分析精度正常和精度劣化的结果，发现 **badcase 的回答存在重复**，并且是在**正常输出一段回答之后**出现重复，**每个 badcase 出现重复的位置也不一样**；
   
   ![精度正常与精度劣化版本的badcase回答对比，劣化版本在正常回答后出现重复且重复位置各不相同](../figures/cases/ascend_deepseek_r1_mla_op_precision_localization/badcase_repeat_response.png)
3. 然后用**纯模型单独跑这条 bad case**，可以复现回答重复的情况，因此**使用纯模型来 dump tensor**；
4. 挑选一条 badcase 及其 token id，与精度正常的回答进行对比，找到**第一个不一致的 token**；
   
   ![badcase回答与精度正常回答的逐token对比，标出第一个不一致的token位置](../figures/cases/ascend_deepseek_r1_mla_op_precision_localization/first_mismatched_token.png)
5. 在精度达标与精度劣化的版本，使用 **dump 工具**指定该 token 位置的 tensor 用于比对。

#### 数据分析

1. 首先对比该 token 位置的 **logits**，发现两个 logits 最大值之间的偏差超出 FP16 数值精度误差范围，说明该误差并非由 FP16 数值精度导致；
   
   ![同一token位置在两个版本上的logits最大值对比，两者偏差超出FP16数值精度误差范围](../figures/cases/ascend_deepseek_r1_mla_op_precision_localization/logits_max_value_diff.png)


2. 排除数值精度误差原因后，继续二分对比 tensor，找到**第 7 层 MLA 算子的输出偏差较大**，余弦相似度不满足精度要求；

![image-viewer](../figures/cases/ascend_deepseek_r1_mla_op_precision_localization/mla_layer7_output_diff.png)
3. 然后对比该算子的**输入 tensor**，确认**输入 tensor 相似度满足要求**，将这组输入输出给到算子同事进行复现定位；
4. 经**算子分析**，怀疑 **FlashDecoding 特性**在特定场景下的数值表现与预期存在偏差，在代码中**关闭该特性重新编译并发布版本**后：

- 数据集精度恢复达标；
- 回答无重复现象。

![image-viewer](../figures/cases/ascend_deepseek_r1_mla_op_precision_localization/flashdecoding_disabled_result.png)

---

## 三、问题根因

**FlashDecoding 特性在部分场景下的数值表现与预期存在差异，影响评测精度，关闭该特性后恢复。**

---

## 四、解决方案

- 在**关闭 FlashDecoding 特性并重新编译发布版本后，数据集评测精度恢复正常**；
- 建议保留该特性的默认关闭策略，与该特性相关问题的修复进展以后续版本发布说明为准。

