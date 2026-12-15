# 昇腾NPU上图像配准小模型精度对齐问题排查与优化实践

## 背景概述

在将 ONNX 格式模型迁移至昇腾 AI 处理器（Ascend）进行部署时，模型精度对齐是保障业务效果的关键环节。由于不同硬件架构在浮点计算舍入规则、内存排布及编译优化策略上存在差异，直接转换往往会导致输出结果与原始框架产生偏差。本文记录了一次典型模型精度不一致问题的排查过程，重点分享如何通过数据流追踪、算子级比对及 ATC 编译参数调优，实现高精度模型的稳定部署。

## 问题现象

模型从 ONNX 转换为 OM 格式后，推理输出结果与原始 ONNX 模型存在明显差异，整体精度指标未达预期，需进行系统性排查与优化。

## 定位与排查过程

### 初步筛查与融合规则调整

首先使用 `msit` 工具进行全量算子比对，发现多处算子存在精度异常。为排除算子融合带来的干扰，尝试关闭融合规则进行纯算子级验证。但在 ATC 转换阶段遇到报错：

![](../figures/cases/ascend_image_registration_model_precision_alignment/atc_disable_fusion_error.png)

初步怀疑 TopK 算子或其前置算子存在问题。经与算子团队协同分析，发现 TopK 的输入数据已存在一定的初始偏差，该算子只是放大了既有误差，并非根因所在。继续向上游追溯，发现 Equal 算子为首个出现精度下降的节点，但下降幅度较小，仍在常规容忍范围内：

![](../figures/cases/ascend_image_registration_model_precision_alignment/topk_equal_compare_1.png)

![](../figures/cases/ascend_image_registration_model_precision_alignment/topk_equal_compare_2.png)

### 真实数据验证与单算子定位

为验证数据预处理链路的影响，采用真实业务数据进行跑测。预处理代码包含图像缩放、灰度转换、归一化及维度扩展等标准操作：

```python
import json
import onnxruntime
import numpy as np
import cv2

model_path = "/data/tmps/superpoint_lightglue_pipeline.onnx"
img01 = cv2.imread("LightGlue-ONNX/assets/sacre_coeur1.jpg")
img02 = cv2.imread("LightGlue-ONNX/assets/sacre_coeur2.jpg")
#n_img01 = cv2.cvtColor(cv2.resize(img01, (1024, 1024)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.
#n_img02 = cv2.cvtColor(cv2.resize(img02, (1024, 1024)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.
n_img01 = cv2.cvtColor(cv2.resize(img01, (1024, 1024)), cv2.COLOR_BGR2GRAY)[np.newaxis, ...][np.newaxis, ...].astype(np.float32) / 255.
n_img02 = cv2.cvtColor(cv2.resize(img02, (1024, 1024)), cv2.COLOR_BGR2GRAY)[np.newaxis, ...][np.newaxis, ...].astype(np.float32) / 255.

h, w = img01.shape[:2]
scale_0 = np.array([
    w / 1024, h / 1024
])
h, w = img02.shape[:2]
scale_1 = np.array([
    w / 1024, h / 1024
])

session = onnxruntime.InferenceSession(model_path, providers=['CUDAExecutionProvider'], provider_options=[{'device_id': 0}])
input_names = session.get_inputs()
output_names = session.get_outputs()

g=np.concatenate((n_img01, n_img02))
print(g.shape)
np.save('input.npy', g)
outputs = session.run([i.name for i in output_names], {input_names[0].name: np.concatenate((n_img01, n_img02))})
#outputs = session.run([i.name for i in output_names], {input_names[0].name:{"image0": n_img01,"image1": n_img02,}})
mkpts0 = outputs[0][0][outputs[1][:, 1:][:, 0]]
mkpts1 = outputs[0][1][outputs[1][:, 1:][:, 1]]
mconf = outputs[2]
kpts0 = mkpts0[:, :] * scale_0
kpts1 = mkpts1[:, :] * scale_1

kpts0, kpts1 = np.round(kpts0).astype(int), np.round(kpts1).astype(int)
```

指定输入后，跑测结果如下：

![](../figures/cases/ascend_image_registration_model_precision_alignment/real_data_inference_result.png)

实测整体精度明显下降、未达预期，而前置算子无明显精度波动，初步判断问题可能源于特定数据分布或预处理后的数值特性，随即开展单算子验证。

### 算子协同与数据流分析

再次与算子团队对齐，确认相关算子实现符合规范。分析认为，ONNX 与 OM 两侧的输入数据在预处理或格式转换阶段可能已存在细微差异，导致后续计算链路逐步累积偏差。

### Dump 数据解析与逐算子比对

为精准定位误差传播路径，编写数据解析与比对脚本。脚本支持解析 ONNX 与 OM 的 Dump 数据，实现 NC1HWC0 到 NCHW 格式的转换，并计算余弦相似度进行逐算子比对：

```python
import os, sys
import numpy as np
sys.path.append(os.getcwd())
import onnxruntime

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    # if norm_vec1 == 0 or norm_vec2 == 0:
    #     return 0
    # else:
    #     return dot_product / (norm_vec1 * norm_vec2)
    return dot_product / (norm_vec1 * norm_vec2)

def convert(shape_from: list, shape_to: list, array: any) -> any:
    """
    Convert the data format from NC1HWC0 to NCHW
    :param shape_from: the shape before convert
    :param shape_to: the shape after convert
    :param array: the one-dimensional array
    :return: the data array of NCHW shape
    """
    _ = shape_to
    n_from = shape_from[0]
    c1_from = shape_from[1]
    h_from = shape_from[2]
    w_from = shape_from[3]
    c0_from = shape_from[4]

    array_shape = array.reshape(n_from, c1_from, h_from, w_from, c0_from)
    tmp_input_tensor = np.transpose(array_shape, axes=(0, 1, 4, 2, 3))
    tmp_input_tensor = tmp_input_tensor.reshape((n_from, c1_from * c0_from, h_from, w_from))
    return tmp_input_tensor

def read_dump_data(dump_data_path):
    cann_path = os.environ.get("TOOLCHAIN_HOME", os.environ.get("ASCEND_TOOLKIT_HOME", ""))
    sys.path.append(os.path.join(cann_path, "tools", "operator_cmp", "compare"))

    from dump_parse.dump_utils import parse_dump_file  # Parser tool from CANN msaccucmp
    from cmp_utils.constant.const_manager import ConstManager
    bin_dump_data = parse_dump_file(dump_data_path, dump_version=ConstManager.OLD_DUMP_TYPE)
    return bin_dump_data

def convert_bin_data_to_npy(bin_dump_data, dtype="uint8"):
    inputs = [np.frombuffer(input_data.data, dtype=dtype) for input_data in bin_dump_data.input_data]
    outputs = [np.frombuffer(output_data.data, dtype=dtype) for output_data in bin_dump_data.output_data]
    return inputs, outputs

print("*"*100)
equal_onnx="/data01/xxx/20250114193948/dump_data/onnx/_extractor_Equal.0.1736854852502597.npy"
equal_onnx_out = np.load(equal_onnx)

equal_onnx_out = np.reshape(equal_onnx_out, (2097152))

equal_onnx_in_1_path = "/data01/xxx/1194495007_extractor_Equal_input_index1.npy" #om数据
equal_onnx_in_1 = np.load(equal_onnx_in_1_path)
equal_onnx_in_1 = np.reshape(equal_onnx_in_1, (2097152))
print("equal_onnx_in_1:", equal_onnx_in_1)
print("equal_in_1_cos:",cosine_similarity(equal_onnx_in_1,equal_in_1))
print("equal_in_0_cos:",cosine_similarity(equal_onnx_in_0,equal_in_0))

equal_onnx_old_in_1="/data01/xxx/20250114193948/dump_data/onnx/_extractor_MaxPool.0.1736854852497571.npy"
equal_onnx_old_in_1 = np.load(equal_onnx_old_in_1)
equal_onnx_old_in_1 = np.reshape(equal_onnx_old_in_1, (2097152))
print("equal_onnx_old_in_1:",equal_onnx_old_in_1)
print("equal_onnx_in_1:", equal_onnx_in_1)
print("equal_om_in_1:",equal_in_1)

print("equal_onnx_in_0:", equal_onnx_in_0)
print("equal_om_in_0:",equal_in_0)

print("9"*100)
equal_om_path = "/data01/xxx/SoftmaxV2._extractor_Softmax.26.4.1738899927387031" #om数据

bin_data =read_dump_data(equal_om_path)
#input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=bool)
input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=np.float32)

# equal_om_out = np.reshape(output_list[0], (4,128,225))
equal_out_0 = output_list[0]
print("equal_om_out_0_shape:",equal_out_0.shape)
print("equal_om_out_0:",equal_out_0)

equal_out_0 = convert([2,5,128,128,16],[],equal_out_0)
equal_out_0 = np.reshape(equal_out_0, (-1))
equal_out_0 = equal_out_0[:2129920]

equal_onnx="/data01/xxx/_extractor_Softmax.0.1738899969701070.npy"
equal_onnx_out_0 = np.load(equal_onnx)
print("equal_onnx_out_0.shape:", equal_onnx_out_0.shape)
equal_onnx_out_0 = np.reshape(equal_onnx_out_0, (2129920))
print("equal_onnx_out_0:", equal_onnx_out_0)

print("equal_out_0_cos:",cosine_similarity(equal_onnx_out_0,equal_out_0))

print("+"*100)
equal_om_path = "/data01/xxx/Conv2D._extractor_convPb_Conv.25.4.1738936135727220" #om数据

bin_data =read_dump_data(equal_om_path)
#input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=bool)
input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=np.float32)

# equal_om_out = np.reshape(output_list[0], (4,128,225))
equal_out_0 = output_list[0]
print("equal_om_out_0_shape:",equal_out_0.shape)
print("equal_om_out_0:",equal_out_0)

equal_out_0 = convert([2,5,128,128,16],[],equal_out_0)
equal_out_0 = np.reshape(equal_out_0, (-1))
equal_out_0 = equal_out_0[:2129920]

equal_onnx="/data01/xxx/_extractor_convPb_Conv.0.1738936170523284.npy"
equal_onnx_out_0 = np.load(equal_onnx)
print("equal_onnx_out_0.shape:", equal_onnx_out_0.shape)
equal_onnx_out_0 = np.reshape(equal_onnx_out_0, (-1))
print("equal_onnx_out_0:", equal_onnx_out_0)

print("equal_out_0_cos:",cosine_similarity(equal_onnx_out_0,equal_out_0))

print("~"*100)
equal_om_path = "/data01/xxx/TransData.trans_TransData_39.28.4.1738899927459872" #om数据

bin_data =read_dump_data(equal_om_path)
#input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=bool)
input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=np.float32)

# equal_om_out = np.reshape(output_list[0], (4,128,225))
equal_out_0 = output_list[0]
print("equal_om_out_0_shape:",equal_out_0.shape)
print("equal_om_out_0:",equal_out_0)

equal_onnx="/data01/xxx/_extractor_Slice.0.1738899969709268.npy"
equal_onnx_out_0 = np.load(equal_onnx)
print("equal_onnx_out_0.shape:", equal_onnx_out_0.shape)
equal_onnx_out_0 = np.reshape(equal_onnx_out_0, (2097152))
print("equal_onnx_out_0:", equal_onnx_out_0)
print("equal_out_0_cos:",cosine_similarity(equal_onnx_out_0,equal_out_0))

print("&"*100)
equal_om_path = "/data01/xxx/MaxPoolV3._extractor_MaxPool.31.4.1738936136275662" #om数据

bin_data =read_dump_data(equal_om_path)
#input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=bool)
input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=np.float32)
print("len(output_list):", len(output_list))
# equal_om_out = np.reshape(output_list[0], (4,128,225))
equal_out_0 = output_list[0]
print("equal_om_out_0_shape:",equal_out_0.shape)
print("equal_om_out_0:",equal_out_0)
equal_out_0 = equal_out_0[:2097152]

equal_onnx="/data01/xxx/_extractor_MaxPool.0.1738936170561397.npy"
equal_onnx_out_0 = np.load(equal_onnx)
print("equal_onnx_out_0.shape:", equal_onnx_out_0.shape)
equal_onnx_out_0 = np.reshape(equal_onnx_out_0, (2097152))
print("equal_onnx_out_0:", equal_onnx_out_0)
print("equal_out_0_cos:",cosine_similarity(equal_onnx_out_0,equal_out_0))

print("%"*100)
equal_om_path = "/data01/xxx/MaxPoolV3._extractor_pool_2_MaxPool.17.4.1738899926496173" #om数据

bin_data =read_dump_data(equal_om_path)
#input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=bool)
input_list,output_list= convert_bin_data_to_npy(bin_data, dtype=np.float32)
print("len(output_list):", len(output_list))
# equal_om_out = np.reshape(output_list[0], (4,128,225))
equal_out_0 = output_list[0]

equal_out_0 = convert([2,8,128,128,16],[],equal_out_0)
equal_out_0 = np.reshape(equal_out_0, (-1))
print("equal_om_out_0_shape:",equal_out_0.shape)
print("equal_om_out_0:",equal_out_0)
# equal_out_0 = equal_out_0[:2097152]

equal_onnx="/data01/xxx/_extractor_pool_2_MaxPool.0.1738899969591541.npy"
equal_onnx_out_0 = np.load(equal_onnx)
print("equal_onnx_out_0.shape:", equal_onnx_out_0.shape)
equal_onnx_out_0 = np.reshape(equal_onnx_out_0, (-1))
print("equal_onnx_out_0:", equal_onnx_out_0)
print("equal_out_0_cos:",cosine_similarity(equal_onnx_out_0,equal_out_0))
```

通过对比 Softmax、Conv2D、TransData、MaxPoolV3 等关键节点，获取了详细的精度分布数据：

![](../figures/cases/ascend_image_registration_model_precision_alignment/per_op_precision_distribution.png)

### 编译参数优化与最终验证

通过调整 ATC 编译参数，重新生成 OM 模型，核心改动为增加 `--precision_mode=must_keep_origin_dtype` 与 `--allow_hf32=allow_hf32` 参数：

```bash
atc --framework=5 --model=/home/xxx/superpoint_lightglue_pipeline.onnx --output=/home/xxx/superpoint_lightglue_pipeline_has_shape --soc_version=Ascend910B4 --input_shape="images:2,1,1024,1024" --precision_mode=must_keep_origin_dtype --allow_hf32=allow_hf32
```

相关跑测命令保持不变：

```bash
msit debug compare -gm /home/xxx/superpoint_lightglue_pipeline.onnx -om /home/xxx/superpoint_lightglue_pipeline_has_shape_linux_aarch64.om -o /home/xxxi --input-shape="images:2,1,1024,1024" --input "/home/xxxi/input_user_case.npy"
```

比对结果如下：

![](../figures/cases/ascend_image_registration_model_precision_alignment/final_aligned_compare_result.png)

## 问题总结与解决方案

**根因**：模型转换时未采用高精度模式，导致生成的 OM 模型存在精度损失。

**解决方案**：调整 ATC 编译参数，核心改动为增加 `--precision_mode=must_keep_origin_dtype` 与 `--allow_hf32=allow_hf32` 参数，重新生成 OM 模型。经 msit 比对验证，模型输出与原始 ONNX 基线对齐，精度指标恢复至预期范围，满足部署要求。
