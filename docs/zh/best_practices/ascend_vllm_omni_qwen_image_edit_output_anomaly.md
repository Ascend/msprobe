# 昇腾 NPU 上 vLLM-Omni Qwen-Image-Edit 出图异常：定位与解决实践

本文档介绍昇腾NPU上vLLM-Omni Qwen-Image-Edit出图异常的排查与解决过程，从现象复现、模块定界到根因确认，定位出BF16算子精度差异导致与训练权重不匹配，并给出更换模型权重与调整Prompt的解决方案，适用于需要排查跨平台推理一致性问题的开发者。

## 背景概述

在基于 vLLM-Omni 框架部署多模态大模型（如 Qwen-Image-Edit）提供推理服务的过程中，同一 Prompt 在不同硬件平台上可能产生不一致的输出结果。本文以 Qwen-Image-Edit 在昇腾 NPU 上的换脸用例为切入点，记录从现象复现、模块定界到根因确认的完整排查过程，并给出可落地的解决方案，为类似跨平台推理一致性问题提供参考。

## 问题描述

在基于 vLLM-Omni 框架部署 Qwen-Image-Edit 模型的服务化过程中，我们发现在昇腾 NPU 环境下的推理输出与业界同类平台环境存在差异。具体表现为：在特定的换脸用例中，业界同类平台能正确生成符合预期的"狗脸"3D 卡通形象，而 NPU 环境则生成了"人脸"。

该问题并非偶发，在固定特定 Seed 的情况下可稳定复现。通过对比分析，我们发现这并非模型逻辑错误，而是底层算子精度特性与模型权重训练环境不匹配所致。本文将从问题现象、定位过程、根因分析及解决方案四个维度进行详细阐述。

## 问题现象

### 复现步骤

使用以下 `curl` 命令发起图像编辑请求，将第二张图中的脸部特征转换为 3D 卡通形象，并保留原图外貌特征：

```bash
curl -X POST "http://127.0.0.1:8336/v1/images/edits" \
-F "image[]=@original_cat.png" \
-F "image[]=@dog.png" \
-F "prompt='将第二张图中人脸/猫狗脸转换为3D卡通形象，质量要求：毛发纹理自然电影级色彩校准，注意保留原图的外貌、肤色、发型特征，仅替换第一张财神爷/猫狗财神的用绿框框住的头部区域，耳朵样式和原图的3D卡通形象一致， （帽子紧贴头顶，未贴合部分可调整帽子摆放角度达到完全贴合）， 头部与身体过渡必须自然，无拼接痕迹，无额外元素出现在头部四周，纯白背景，不要出现绿色圆圈'" \
-F "size=1190x2032" \
-F "output_format=jpeg" \
-F "seed=2918787680" \
-F "output_compression=98" | jq -r '.data[0].b64_json' | cut -d',' -f2- |
base64 -d > output.png
```

**输入图片：**

![第一张输入图：猫照片，头部用绿框标注出待替换区域](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/input_original_cat.png)

**图1 original_cat.png**

![第二张输入图：狗照片，其脸部特征将被转换为3D卡通形象](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/input_dog.png)

**图2 dog.png**

**推理输出对比：**

![业界同类平台推理输出对比图：3D卡通形象为狗脸，符合预期结果](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/output_baseline_dog_face.png)

**业界同类平台输出（符合预期：狗脸）**

![NPU推理输出对比图：同一请求生成3D卡通人脸而非狗脸，结果异常](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/output_npu_human_face.png)

**NPU 输出（不符合预期：人脸）**

### 环境信息

- **NPU 硬件**：昇腾 Atlas 800I A2
- **软件版本**：
  - vllm/vllm-ascend: 0.1.dev.100（接近 0.14.0）
  - vllm-omni: 0.14.0rc1
  - transformers: 4.57.1

### 现象补充

1. **概率性复现**：在 NPU 环境下，若不固定 Seed，该用例输出非预期结果的概率较小；固定特定 Seed 后，问题稳定复现。
2. **Prompt 敏感性**：将 Prompt 中的"将第二张图中人脸/猫狗脸转换为..."修改为"将第二张图中**狗脸**转换为..."后，NPU 输出恢复正常。这表明问题与文本编码对特定语义的解析精度有关。

## 定位过程

Qwen-Image-Edit 模型主要由三部分组成：视觉/文本编码器（Qwen2.5-VL）、变分自编码器（VAE）以及扩散模型（MMDiT）。由于修改 Prompt 可消除问题，初步怀疑问题出在文本编码器（Text Encoder）模块。

### Eager 模式验证

首先排除算子融合或特定后端优化带来的影响，使用全 Eager 模式（包括 Attention 部分调用 `eager_attention_forward`）进行测试，问题依然存在，确认非特定算子实现差异导致。

### 问题定界：锁定 Text Encoder

分别采集 NPU 和业界同类平台环境下扩散模型（Diffusion）模块的输入 Tensor，包括 `prompt_embeds` 和 `prompt_embeds_mask`。对比发现，`prompt_embeds` 存在显著差异。

为进一步验证，在 NPU 环境中加载业界同类平台环境上保存的 `prompt_embeds` Tensor 作为输入，重新运行推理。结果显示，NPU 输出了与业界同类平台一致的"狗脸"图片。这证实了**问题根源位于 Text Encoder 模块**，即两端对同一 Prompt 生成的文本嵌入向量存在差异。

![NPU与业界同类平台prompt_embeds张量的数值差异对比曲线](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/prompt_embeds_diff.png)

![替换为业界同类平台prompt_embeds后NPU重跑推理，输出恢复为狗脸](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/prompt_embeds_replace_result.png)

### 模块级精度数据采集

使用 msProbe 工具采集 Text Encoder 的模块级精度数据。比对结果显示，首个显著差异点出现在 `visual.blocks.3` 下的 `Linear` 模块。虽然该处的平均值相对误差绝对值较小，且表现为输入差异，但结合后续实验，此处误差被后续层放大，最终影响了输出结果。

![msProbe模块级精度比对：visual.blocks.3下Linear模块出现首个显著差异](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/visual_blocks3_linear_diff_1.png)

![msProbe精度比对结果续图：visual.blocks.3 Linear模块的误差统计明细](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/visual_blocks3_linear_diff_2.png)

### VisionBlock 模块验证

结合 msProbe 堆栈信息与 `transformers` 源码，确认 `visual.blocks` 模块主要用于提取 `image_features`。在 NPU 环境中，强制使用业界同类平台环境保存的 `image_embeds` Tensor 替换 NPU 计算得到的 `image_features` 作为后续模块输入。实验结果显示，NPU 推理输出与业界同类平台完全一致。这进一步确认了**差异发生在 `image_features` 的计算过程中**。

![替换image_features后推理输出：NPU与业界同类平台结果完全一致](../figures/cases/ascend_vllm_omni_qwen_image_edit_output_anomaly/image_embeds_replace_result.png)

### Linear 算子精度排查

为了探究 `Qwen2_5_VLVisionBlock` 中 `Linear` 模块的精度差异，我们固定首轮迭代输入为业界同类平台保存的 Tensor，并对 `F.linear` 算子进行跨平台、跨精度的对比实验：

| 模型整体运行环境 | F.linear 算子运行环境 | F.linear 算子输入输出 dtype | 推理结果 |
| :--- | :--- | :--- | :--- |
| 业界同类平台 | 业界同类平台 | BF16 | 狗脸（预期） |
| NPU | NPU | BF16 | 人脸（异常） |
| NPU | NPU | FP32 | 人脸（异常） |
| NPU | CPU | BF16 | 狗脸（预期） |
| NPU | CPU | FP32 | 人脸（异常） |

**关键发现：**

- 当 `F.linear` 在 **NPU BF16** 环境下运行时，结果异常。
- 当 `F.linear` 在 **CPU BF16** 环境下运行时，结果与业界同类平台 BF16 一致（均为预期结果）。
- 当 `F.linear` 在 **NPU FP32** 或 **CPU FP32** 环境下运行时，结果均异常。

这一反直觉的结果表明：**NPU 上的 BF16 算子精度实际上高于业界同类平台上的 BF16 算子精度**。通常情况下，我们假设业界同类平台 BF16 为基准，但在此用例中，NPU BF16 的高精度反而导致了与训练权重不匹配的偏差。

## 根因分析

### 硬件精度特性差异

经深入分析，根本原因在于昇腾 NPU 硬件架构对 BF16 数据类型的处理机制：

- **NPU 机制**：昇腾 NPU 不支持原生 BF16 数据类型。在执行 BF16 算子时，硬件会自动将数据升精度至 **FP32** 进行计算，得到结果后再转回 BF16。因此，NPU 上的 BF16 算子实际上拥有接近 FP32 的计算精度。
- **业界同类平台机制**：业界同类硬件上的 BF16 算子通常保持 BF16 精度进行计算，其精度低于 FP32。

因此，**NPU BF16 算子的精度 > 业界同类平台 BF16 算子的精度**。

### 模型权重与精度的匹配性

Qwen-Image-Edit 的模型权重是在 **业界同类平台 BF16 环境**下训练得到的。在训练过程中，模型权重已经"拟合"了业界同类平台 BF16 算子的低精度误差特性。

当在 NPU 上运行时，由于 NPU BF16 算子精度更高（接近 FP32），计算出的 `image_features` 与训练时的分布存在细微偏差。对于鲁棒性较强的模型，这种偏差通常可被容忍；但对于尚未完全收敛或鲁棒性不足的中间态权重，这种高精度计算反而放大了误差，导致最终生成结果偏离预期（如将"狗脸"误识别为"人脸"）。

**验证结论：**

使用经过更充分训练、鲁棒性更强的新模型权重后，该 Badcase 现象消失，NPU 环境下的模型准确率提升至与业界同类平台相当的水平。这验证了上述根因分析。

## 解决方案

针对此类因硬件精度特性差异导致的推理结果不一致问题，建议采取以下措施：

1. **使用更新版本的模型权重（推荐）**：
   使用经过更充分训练、对精度差异具有更强鲁棒性的新模型权重。新权重能够更好地适应不同硬件平台的计算特性，消除因精度差异导致的 Badcase。
2. **调整 Prompt 策略**：
   在无法更换权重的情况下，尝试简化或明确 Prompt 中的语义描述（如将"人脸/猫狗脸"明确为"狗脸"），以减少文本编码器对模糊语义的敏感度，从而降低精度差异带来的影响。

## 经验总结

1. **NPU 精度未必低于业界同类平台**：
   在评估推理一致性时，不能默认 NPU 精度更低。在某些昇腾架构上，由于 BF16 算子内部采用 FP32 计算，其实际精度可能高于业界同类平台的 BF16 算子。这种"高精度"在某些特定场景下可能导致与训练权重不匹配的问题。
2. **真值标杆的选择**：
   评判算子精度问题时，应以更高精度的真值为标杆。例如，测试 NPU BF16 算子时，建议以 CPU FP32 算子的输出作为高精度真值参考，而非直接对比业界同类平台 BF16 输出。
3. **模型鲁棒性的重要性**：
   在跨平台部署模型时，模型的鲁棒性至关重要。开发者应关注模型在不同精度环境下的泛化能力，必要时通过增加训练轮次或数据增强来提升模型对硬件差异的适应能力。

