# InternLM2 在昇腾 NPU 上 LLaMAFactory 与 MindSpeed-LLM 精度对齐实践

## 背景概述

在大模型微调场景中，同一模型在不同训练框架下的精度一致性是评估框架可靠性的关键。本文记录了 InternLM2 模型在 MindSpeed-LLM 与 LLaMAFactory 两个框架上进行微调时出现精度差异的排查与对齐过程，为昇腾 NPU 上的多框架精度对齐提供参考方法。

## 问题现象

InternLM2 模型在 MindSpeed-LLM 与 LLaMAFactory 上的微调精度存在较大差异，需要定位差异来源并完成对齐。

## 问题定位过程

**1. 参数配置对齐**

对齐两个框架的训练参数配置，确保超参数一致。

**2. 输入对齐**

- MindSpeed-LLM 增加参数 `--no-shuffle`，LLaMAFactory 增加 `disable_shuffling: true`。
- 单卡输入对齐：打印输入对比，发现两边输入存在误差。检查发现 LLaMAFactory 近期修改了 templates 的定义，导致 alpaca 模板数据预处理后两边不一致；改为两个框架一致的 llama2 模板后，单卡输入初步对齐。

**（1）MindSpeed-LLM 修改**

```python
mindspeed_llm/tasks/posttrain/sft/sft_trainer.py 的 get_batch下76行加上
from megatron.training import get_tokenizer
if torch.distributed.get_rank() == 0:
    with open('input-tokens-npu.txt', 'a') as file:
         tokenizer = get_tokenizer()
         print("Input tokens of current step is:", tokens, "with shape", tokens.shape)
         print("which is:", tokenizer.detokenize(*tokens))
```

**（2）LLaMAFactory 修改**

```python
src/llamafactory/train/sft/trainer.py def compute_loss
if torch.distributed.get_rank() == 0:
    with open('input-tokens-gpu.txt', 'a') as file:
         print("Input tokens of current step is:", inputs['input_ids'], "with shape", inputs['input_ids'].shape,file=file)
         decoded_inputs = self.processing_class.batch_decode(inputs['input_ids'], skip_special_tokens=False)
         print("which is:",decoded_inputs[0],file=file)
         # decoded_inputs = self.processing_class.decode([402], skip_special_tokens=False)
         # print("402 is:",decoded_inputs)
```

**3. 前向对齐**

将 lr 设置为 0、关闭 shuffle 后对比输出结果，发现每隔一个 epoch 误差明显增大。定位发现当前 global batch size 设置不能整除样本数，导致两边 epoch 截断不同；修改使 gbs 整除样本数后，误差突变消失，前向对齐。

截断数据集：数值为数据集最大可被 gbs 整除的条数（图中数值仅为参考，可按实际数据集样本数截断）。

MindSpeed-LLM 修改 `mindspeed-llm/tasks/preprocess/decoder_packed_mtf_dataset.py`：

![image](../figures/cases/ascend_internlm2_llamafactory_mindspeed_alignment/mindspeed_llm_dataset_truncate_code.png)

LLaMAFactory 修改 `src/llamafactory/data/loader.py`：

![image](../figures/cases/ascend_internlm2_llamafactory_mindspeed_alignment/llamafactory_loader_truncate_code.png)

## 验证

- 单卡单层对齐

- 八卡全参对齐（原数据集 alpaca_en_demo 数据量较小，更换大数据集验证）

输入对齐时临时使用 llama2 模板，LLaMAFactory 有 intern2 模板，在 LLM 仓库中新增该模板处理数据。

![image](../figures/cases/ascend_internlm2_llamafactory_mindspeed_alignment/alignment_verification_result.png)

## 结论

通过参数配置对齐、输入对齐、前向对齐三步排查，完成了 InternLM2 在 MindSpeed-LLM 与 LLaMAFactory 上的精度对齐，单卡单层与八卡全参验证均通过。
