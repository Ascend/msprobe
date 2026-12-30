# PyTorch场景精度比对

## 简介

- 本节主要介绍通过命令行和比对函数的方式进行 CPU 或 GPU 与 NPU 的精度数据比对，执行精度比对操作前需要先完成 CPU 或 GPU 与 NPU 的精度数据 dump，参见《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》。

- msProbe 使用子命令 compare 进行比对，可支持单卡和多卡场景的精度数据比对。

- 比对函数均通过单独创建精度比对脚本执行，可支持单卡和多卡场景的精度数据比对。

- 工具性能：比对数据量较小时（单份文件小于 10 GB），比对速度 0.1 GB/s；比对数据量较大时，速度 0.3 GB/s。推荐环境配置：独占环境，CPU 核心数 192，固态硬盘（IO 速度参考：固态硬盘 > 500 MB/s，机械硬盘 60 ~ 170 MB/s）。用户环境性能弱于标准约束或非独占使用的比对速度酌情向下浮动。比对速度的计算方式：两份比对文件大小/比对耗时。

**使用场景**

- 同一模型，从 CPU 或 GPU 移植到 NPU 中存在精度下降问题，对比 NPU 芯片中的 API 计算数值与 CPU 或 GPU 芯片中的 API 计算数值，进行问题定位。
- 同一模型，进行迭代（模型、框架版本升级或设备硬件升级）时存在的精度下降问题，对比相同模型在迭代前后版本的 API 计算数值，进行问题定位。
- 以上两个场景下，当存在无法自动匹配的API和模块时，则通过用户手动指定可以比对的API或模块来自定义映射关系，进行比对。

**注意事项**

- NPU 自研 API，在 CPU 或 GPU 侧若没有对应的 API，该 API 的 dump 数据不比对。
- NPU 与 CPU 或 GPU 的计算结果误差可能会随着模型的执行不断累积，最终会出现同一个 API 因为输入的数据差异较大而无法比对的情况。
- CPU 或 GPU 与 NPU 中两个相同的 API 会因为调用次数不同导致无法比对或比对到错误的 API，不影响整体运行，该 API 忽略。

**API 匹配条件**

进行精度比对时，需要判断 CPU 或 GPU 的 API 与 NPU 的 API 是否可以比对，须满足以下匹配条件：

- 两个 API 的名称相同，API 命名规则：`{api_type}.{api_name}.{api调用次数}.{前向反向}.{输入输出}.{index}`，如：Functional.conv2d.1.backward.input.0。
- 两个 API 输入输出的 Tensor 数量相同。

通常满足以上两个条件，工具就认为是同一个 API，成功进行 API 的匹配，后续进行相应的计算。

## 使用前准备

**环境准备**

安装msProbe工具，详情请参见《[msProbe安装指南](../../install_guide/msprobe_install_guide.md)》。

**约束**

仅支持PyTorch场景。

## 精度比对功能介绍

### 功能说明

使用命令行工具对精度数据进行比对，输出比对结果。

> [!NOTE]
>
> - 本功能支持在Linux和Windows环境下执行，且Windows环境与Linux环境操作完全一致，通过命令行方式执行。Windows仅支持统计数据模式的精度比对。
>
> - 仅支持 task 配置为 statistics 或 tensor 时采集的精度数据进行比对。

### 命令格式

```shell
msprobe compare -tp <target_path> -gp <golden_path> [options]
```

### 参数说明

| 参数名                                | 可选/必选 | 说明                                                                                                                                                                               |
|------------------------------------| -------- |----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| -tp或--target_path                  | 必选     | NPU环境下的dump.json路径（单卡场景）或dump目录（多卡场景），str 类型。                                                                                                                                    |
| -gp或--golden_path                  | 必选     | CPU、GPU或NPU环境下的dump.json路径（单卡场景）或dump目录（多卡场景），str 类型。                                                                                                                            |
| -o或--output_path                   | 可选     | 配置比对结果文件存盘目录，str 类型，默认在当前目录创建output目录。默认输出csv文件，文件名称基于时间戳自动生成，格式为：`compare_result_{timestamp}.csv`。传入`--xlsx`时输出xlsx文件。<br>提示：output目录下与结果文件同名的文件将被删除覆盖。                                                      |
| --xlsx                              | 可选     | 配置比对结果输出为xlsx格式。默认不配置，表示输出csv格式。                                                                                                                                                |
| -fm或--fuzzy_match                  | 可选     | 模糊匹配。开启后，对于网络中同一层级且命名相同仅调用次数不同的 API，可匹配并进行比对。通过直接配置该参数开启，默认未配置，表示关闭。                                                                                                             |
| -dm或--data_mapping                 | 可选     | 自定义映射关系比对。需要指定自定义映射文件*.yaml。自定义映射文件的格式请参见[自定义映射文件（data_mapping）](#自定义映射文件data_mapping)。仅[API和模块无法自动匹配场景](#api和模块无法自动匹配场景)需要配置。仅支持逐卡比对。                                           |
| -cm或--cell_mapping                 | 可选     | 不同平台、不同配置的模块比对。配置该参数时表示开启不同平台、不同配置的模块比对功能，可以指定自定义映射文件*.yaml，不指定映射文件表示不映射比对。自定义映射文件的格式请参见[自定义映射文件（cell_mapping）](#自定义映射文件cell_mapping)。仅[不同平台、不同配置下的模块比对场景](#不同平台不同配置下的模块比对)需要配置。 |
| -da或--diff_analyze                 | 可选     | 自动识别网络中首差异节点，支持md5、统计量等dump数据。支持单卡/多卡场景。通过直接配置该参数开启，默认未配置，表示关闭。                                                                                                                  |
| -tensor_log或--is_print_compare_log | 可选     | 配置是否开启单个模块或API的日志打印，仅支持msProbe工具dump的Tensor数据。通过直接配置该参数开启，默认未配置，表示关闭。                                                                                                            |
| --consistent_check | 可选     | 配置是否开启verl训推一致性比对。通过直接配置该参数开启，默认未配置，表示关闭。仅[verl训推一致性比对场景](#verl训推一致性比对场景)需要配置。                                                                                                   |
| --backend | 可选     | verl训推一致性比对时指定的训练后端，取值为fsdp或megatron。须先配置--consistent_check，如不配置--consistent_check，单独配置--backend不生效。                                                                             |
| --config | 可选     | Tensor后处理配置文件路径，指定yaml格式的校准文件。用于量化场景下对dump的Tensor进行矩阵乘校准。配置文件格式请参见[matmul.yaml](../../../../python/msprobe/core/compare/tensor_postprocess/matmul.yaml)。仅PyTorch场景支持。 |

### 使用示例

#### 整网比对场景

整网比对场景是包含：CPU 或 GPU 与 NPU环境的 API 计算数值的整网数据比对；相同模型不同迭代版本的 API 计算数值的整网数据比对。

支持单卡和多卡，可同时比对多卡的 dump 数据。多机场景需要每个设备单独执行比对操作。

   > [!NOTE] 无效数据清理说明
   >
   > - 为适配部分 API 在真实场景中的变长输出（例如尾部 padding 区域携带无效值），比对在指标计算前支持按规则对两侧输出做无效数据清理。
   > - 支持通过 [api_output_postprocess.yaml](../../../../python/msprobe/core/common/output_postprocess/api_output_postprocess.yaml) 配置 `compare_handlers`，对指定 API 的无效数据清理后再进行比对。
   > - 当前默认已预置 handler 的 API 包括 `npu_dequant_swiglu_quant` 和 `npu_grouped_matmul`。
   > - 处理函数脚本需放在 [output_postprocess](../../../../python/msprobe/core/common/output_postprocess/) 目录路径下，支持相对路径或绝对路径配置。
   > - 该能力仅在真实数据模式生效；统计数据模式和 MD5 模式下不生效。
   > - 新增规则时，直接在对应侧追加 `API -> handler` 映射即可。

1. 参见《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》完成 CPU 或 GPU 与 NPU 的精度数据 dump。

2. 运行命令示例：

   单卡场景：

   ```shell
   msprobe compare -tp /target_dump/dump.json -gp /golden_dump/dump.json -o ./output
   ```

   多卡场景(-tp和-gp需填写到step层级，即rank的上一层级)：

   ```shell
   msprobe compare -tp /target_dump/step0 -gp /golden_dump/step0 -o ./output
   ```

3. 查看比对结果，请参见 [精度比对结果分析](#精度比对结果分析)。

#### API和模块无法自动匹配场景

当存在无法自动匹配的API和模块时，则用户可以通过提供自定义映射关系的配置文件来告知工具可匹配的API或模块，进行比对。

1. [config.json](../../../../python/msprobe/config.json)文件level配置为L0或L1、task配置为tensor或statistics并指定需要dump的API或模块名。

2. 参见《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》完成 CPU 或 GPU 与 NPU 的精度数据 dump。

3. 运行命令：

   ```shell
   msprobe compare -tp /target_dump/dump.json -gp /golden_dump/dump.json -o ./output -dm data_mapping.yaml
   ```

   data_mapping.yaml文件配置请参见[自定义映射文件（data_mapping）](#自定义映射文件data_mapping)。

   该场景不支持-fm模糊匹配。

4. 查看比对结果，请参见 [精度比对结果分析](#精度比对结果分析)。

#### 不同平台不同配置下的模块比对

1. 配置[config.json](../../../../python/msprobe/config.json)文件level配置为L0、task配置为tensor或statistics。

2. 参见《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》完成 CPU 或 GPU 与 NPU 的精度数据 dump。

3. 执行如下示例命令进行比对：

   ```shell
   msprobe compare -tp /target_dump/dump.json -gp /golden_dump/dump.json -o ./output -cm cell_mapping.yaml
   ```

   cell_mapping.yaml文件配置请参见[自定义映射文件（cell_mapping）](#自定义映射文件cell_mapping)。

#### 首差异算子节点识别场景

首差异算子节点识别场景是指：CPU或GPU与NPU环境的网络中通过`msprobe dump`保存数据的数据分析，找到网络精度问题中出现的首个差异算子节点。

支持单卡和多卡，可同时比对多卡的dump数据。

执行步骤：

1. [config.json](../../../../python/msprobe/config.json)文件level配置为L0或L1、task配置为tensor或statistics(也可设置 `summary_mode`为 `md5`)并指定需要dump的API或模块名。
2. 参见《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》完成 CPU 或 GPU 与 NPU 的精度数据 dump。
3. 运行命令:
   单卡场景：

   ```shell
   msprobe compare -tp /target_dump/dump.json -gp /golden_dump/dump.json -o ./output -da
   ```

   多卡场景(-tp和-gp需填写到step层级，即rank的上一层级)：

   ```shell
   msprobe compare -tp /target_dump/step0 -gp /golden_dump/step0 -o ./output -da
   ```

4. 查看比对结果，在用户指定输出目录下会生成`compare_result_rank{rank_id}_{timestamp}.json`以及`diff_analyze_{timestamp}.json`。
    - 目录结构：

        ```ColdFusion
        output/
        ├── compare_result_rank0_{timestamp}.json
        ├── compare_result_rank1_{timestamp}.json
        ├── diff_analyze_{timestamp}.json
        ```

    - `compare_result_rank{rank_id}_{timestamp}.json`：包含该rank比对结果，包括API或模块名、比对状态、比对指标等。
    - `diff_analyze_{timestamp}.json`：包含首差异算子节点识别结果，包括算子节点名、算子类型、算子位置等。

#### verl训推一致性比对场景

verl训推一致性比对场景：verl强化学习prefill阶段训练和推理数据的比对。

**说明**：

- 目前支持fsdp后端和megatron后端的dump采集的训推L0级别Tensor数据的比对。支持的模型为Qwen3-30B、Qwen3-32B、Qwen3-4B、Qwen2.5-0.5B。
- verl训推一致性场景dump需要保存训练和推理两份数据，注意需保证两次dump的路径不同，否则会导致dump数据覆盖。比对时，-tp参数需指定为训练数据，-gp参数需指定为推理数据。
- verl相关详细介绍请参考[VERL 官方仓库](https://github.com/verl-project/verl)

1. 完成模型前置处理和训练推理精度数据dump。
   - verl < v0.7.0：参见《[fsdp训练后端verl训推一致性比对数据采集](../dump/verl_fsdp_consistency_preprocess_dump.md)》和《[megatron训练后端verl训推一致性比对数据采集](../dump/verl_megatron_consistency_preprocess_dump.md)》。
   - verl v0.7.0至v0.8.0：参见《[异步架构verl训推一致性比对数据采集](../dump/verl_async_consistency_preprocess_dump.md)》。
   - verl v0.9.0.dev：参见《[verl V1 Trainer训推一致性比对数据采集](../dump/verl_v1_trainer_consistency_preprocess_dump.md)》。

2. 运行命令示例：

   单卡场景：

   ```shell
   msprobe compare -tp /train_dump/dump.json -gp /infer_dump/dump.json --consistent_check --backend fsdp -o ./output
   ```

   多卡场景：

   ```shell
   msprobe compare -tp /train_dump/step0 -gp /infer_dump/step0 --consistent_check --backend fsdp -o ./output
   ```

   考虑到verl多卡场景训推时数据切分的随机性，训练和推理dump的数据可能在不同卡下分配不均，这种情况下须使用单卡比对；如果训练和推理dump的数据在每张卡的数量是一一对应的，那么可以直接指定rank父目录（step层级）进行多卡比对。

3. 查看比对结果，请参见 [精度比对结果分析](#精度比对结果分析)。

#### 动态图单点数据比对场景

单点数据比对场景：CPU 或 GPU 与 NPU 环境的网络中单点保存的数据比对。

单点数据比对支持单卡比对和多卡比对。多机场景需要每个设备单独执行比对操作。

1. 参见《[单点保存工具](../dump/debugger_save_instruct.md)》完成 CPU 或 GPU 与 NPU 的动态图场景单点数据采集。

2. 运行命令示例：

   单卡场景：

   ```shell
   msprobe compare -tp /target_dump/debug.json -gp /golden_dump/debug.json -o ./output
   ```

   多卡场景(-tp和-gp需填写到step层级，即rank的上一层级)：

   ```shell
   msprobe compare -tp /target_dump/step0 -gp /golden_dump/step0 -o ./output
   ```

3. 查看比对结果，请参见 [精度比对结果分析](#精度比对结果分析)。

#### Tensor 后处理场景

某些场景（如量化感知训练）下，dump 出的 Tensor 是反量化后的结果，并非原始 Tensor。例如反量化过程在原始 Tensor 基础上右乘了一个旋转矩阵，导致 dump 出的 Tensor 与基准 Tensor 存在系统性偏差。

为了还原出原始 Tensor 进行精度比对，可以在比对流程中插入 Tensor 后处理步骤，对指定算子 dump 出的 Tensor 乘以校准 Tensor（如旋转矩阵的逆矩阵），抵消旋转的影响。

支持三种矩阵乘模式：

| 模式 | 操作 | 适用场景 |
|------|------|----------|
| `right_matmul` | `tensor * mat` | 右乘校准 |
| `left_matmul` | `mat * tensor` | 左乘校准 |
| `left_right_matmul` | `mat_left * tensor * mat_right` | 左右乘校准 |

> [!NOTE]
>
> - Tensor 后处理仅在**真实数据模式**下生效（即 dump 时 config.json 中 `task` 配置为 `"tensor"`）。统计数据模式和 MD5 模式下不生效。
> - 校准配置文件yaml文件中，如果同时配置左乘、右乘、左右乘，都会生效，且只会生效一次。
>

配置方式：

1. 创建校准配置文件（yaml 格式，如名为matmul_sample.yaml），参考 [matmul.yaml](../../../../python/msprobe/core/compare/tensor_postprocess/matmul.yaml) 模板。yaml 配置文件也可以自动化生成，实现方式参见 MindStudio-Agent 中[量化 Skills](https://gitcode.com/Ascend/msagent/tree/pre-research/skills#23-%E9%87%8F%E5%8C%96-skills) 下的 msprobe-postprocess-yaml skill。校准 tensor 文件支持 `.pt` 和 `.npy` 格式，路径支持使用绝对路径或相对路径。

   配置示例（右乘模式）：

   ```yaml
   right_matmul:
     target_tensor_map:
       "/home/user/calib/to_scale.pt":
         - "Tensor.to.0.forward.input.0.pt"
         - "Tensor.to.1.forward.input.0.pt"
       "/home/user/calib/to_offset.pt":
         - "Add.0.forward.output.0.pt"
     golden_tensor_map:
       "/home/user/calib/to_scale.npy":
         - "Tensor.to.0.forward.input.0.pt"
       "/home/user/calib/to_offset.npy":
         - "Add.0.forward.output.0.pt"
   ```

   左乘模式、右乘模式和左右乘模式的配置细节请参见 [matmul.yaml](../../../../python/msprobe/core/compare/tensor_postprocess/matmul.yaml) 中的注释说明。

2. 参见《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》完成 CPU 或 GPU 与 NPU 的精度数据 dump。

3. 执行比对命令，通过 `--config` 指定校准配置文件：

   ```shell
   msprobe compare -tp /target_dump/dump.json -gp /golden_dump/dump.json -o ./output --config matmul_sample.yaml
   ```

4. 查看比对结果，请参见 [精度比对结果分析](#精度比对结果分析)。

#### 自定义比对算法场景

某些场景下，内置的比对算法无法满足业务诉求，用户可以自定义算法进行比对。

> [!NOTE]
>
> 仅在**真实数据模式**下生效（即 dump 时 config.json 中 `task` 配置为 `"tensor"`）。统计数据模式和 MD5 模式下不生效。用户自定义比对算法Python文件只能用来进行精度比对，执行精度比对时会被运行，文件安全性和传入参数的安全性由用户保证。

配置方式：

1. 通过如下命令找到msprobe安装路径：

   ```shell
   python -c "import msprobe, os; print(os.path.dirname(msprobe.__file__))"
   ```

2. 进入`core/compare/algorithm/custom_algorithm`目录（相对msprobe安装路径），创建.py格式文件。

   - .py文件命名需满足规则：“alg_{algorithm_name}.py”，其中，algorithm_name为算法名，算法名只能包含数字、小写字母和_。
   - .py文件内容需要满足以下规则：

      ```python
      import torch
      def column_name() -> str: # 算法结果展示的列名，需要保证唯一
          # 以下为示例
          return "MaxAbsError"

      def compare(n_value: torch.Tensor, b_value: torch.Tensor): # 进行比对的算法实现
          # 以下为示例
          diff = torch.abs(n_value - b_value)
          max_abs = diff.max()
          return max_abs.item()
      ```

      **参数说明**

      | 参数名          | 说明                             |
      |--------------|--------------------------------|
      | n_value      | target_path侧对应的单条数据，类型是`torch.Tensor`  |
      | b_value      | golden_path侧对应的单条数据，类型是`torch.Tensor` |

      **返回值说明**

      算法比对结果：支持`int`、`float`、`str`三种类型。当算法比对结果不满足约束或者算法执行异常时，算法比对结果会被置为`unsupported`

#### 自定义标签比对场景

在dump时用同名标签包裹NPU与标杆环境的模块或算子（可不同命名、不同实现逻辑），标签作用域内的条目按**标签配对规则**比对。

**标签配对规则**：

1. 同标签两侧圈住的forward调用次数一致且非零时成组配对。
2. 条目先按名字匹配，配不上则按序号结对（循环逐次对应）。
3. 条目内行按槽位（input,output等）一一对照，参数梯度行按模块基名与参数名对应。
4. 未成组的标签退回普通比对并告警。

操作步骤如下：

1. 用同名标签分别包裹NPU与标杆环境的待比对模块或算子，并完成两侧的精度数据dump。

   打标签方法请参见《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》的[自定义标签](../dump/pytorch_data_dump_instruct.md#自定义标签)章节。

2. 执行比对。

   > [!NOTE] 标签比对自动触发说明
   >
   > compare会自动触发标签比对，条件如下：
   >
   > - dump数据中存在自定义标签。
   > - 比对时不配置`-fm`、`-cm`、`-am`、`-dm`、`-da`、`--consistent_check`参数。
   > - 若配置了上述参数，不触发标签比对，并告警提示，按所配置的模式比对。
   > - 标签比对仅支持统计数据模式与真实数据模式；MD5模式的数据不触发标签比对，会告警提示并按普通比对进行。

   ```shell
   msprobe compare -tp /target_dump/dump.json -gp /golden_dump/dump.json -o ./output
   ```

3. 查看比对结果，请参见 [自定义标签比对结果分析](#自定义标签比对结果分析)。

### 输出说明

比对完成则打印提示信息：msprobe compare ends successfully.

- 单卡场景：默认在配置的输出路径中生成.csv后缀的文件，文件名称基于时间戳自动生成，格式为：compare_result\_{timestamp}.csv。若配置`--xlsx`，则生成.xlsx后缀文件，格式为：compare_result\_{timestamp}.xlsx。

- 多卡场景：默认在配置的输出路径中生成多个.csv后缀的文件，文件名称基于时间戳自动生成，格式为：compare_result_rank{rank_id}_{timestamp}.csv。若配置`--xlsx`，则生成多个.xlsx后缀文件，格式为：compare_result_rank{rank_id}_{timestamp}.xlsx。

- 首差异算子节点识别场景:

  完成则打印：Saving json file to disk: /output_path/compare_result_rank{rank_id}\_{timestamp}.json和The analyze result is saved in: /output_path/diff_analyze\_{timestamp}.json

  在配置的输出路径中，生成多个.json后缀的文件，文件名称基于时间戳自动生成，格式为：compare_result_rank{rank_id}\_{timestamp}.json和diff_analyze\_{timestamp}.json。

- 动态图单点数据比对场景：

   默认在配置的输出路径中生成.csv后缀的文件，文件名称基于时间戳自动生成，格式为：debug_compare_result_(rank_id/proc_id)_{timestamp}.csv。若配置`--xlsx`，则生成.xlsx后缀的文件，格式为：debug_compare_result_(rank_id/proc_id)_{timestamp}.xlsx。

- 自定义标签比对场景：

  与上述各场景具有相同的结果文件。

### 输出结果文件说明

#### 精度比对结果分析

PyTorch 精度比对是以 CPU 或 GPU 的计算结果为标杆，通过计算精度评价指标判断 API 在运行时是否存在精度问题。

默认输出的 `compare_result_{timestamp}.csv` 文件列出了所有执行精度比对的 API 详细信息和比对结果；配置`--xlsx`时，输出文件为 `compare_result_{timestamp}.xlsx`。示例如下：

![精度比对结果文件示例表格，展示API信息与Result、Err_Message等比对指标列](../../figures/compare_result_1.png)

![compare_result结果文件示例：比对指标与Result、Err_message列的表格内容](../../figures/compare_result_2.png)

![compare_result结果文件示例：比对指标与Data_Name等列的数据展示](../../figures/compare_result_3.png)

**提示**：在比对结果文件中，可以通过：Result（比对结果）、Err_Message（错误信息提示）定位可疑算子，但鉴于每种指标都有对应的判定标准，还需要结合实际情况进行判断。

#### 指标说明

精度比对从三个层面评估 API 的精度，依次是：真实数据模式、统计数据模式和 MD5 模式。比对结果分别有不同的表头。

三种模式表示采集的不同类型数据。数据采集操作请参见《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》。

真实数据模式：数据采集时配置config.json中task字段为"tensor"，落盘统计量和全量Tensor。

统计数据模式：数据采集时配置config.json中task字段为"statistics"，summary_mode字段为"statistics"，仅落盘统计量。

MD5模式：数据采集时配置config.json中task字段为"statistics"，summary_mode字段为"md5"或"xor"。配置为"md5"时，仅落盘统计量和md5值；配置为"xor"时，仅落盘XOR校验值。

**公共表头**：

|dump 数据模式|NPU Name (NPU 的 API 名)| Bench Name (Bench 的 API 名) |NPU Dtype (NPU 数据类型)| Bench Dtype (Bench 数据类型) |NPU Tensor Shape (NPU 张量形状)| Bench Tensor Shape (Bench 张量形状) | NPU Requires_grad (NPU tensor是否计算梯度) | Bench Requires_grad (Bench tensor是否计算梯度) |
|:-:|:-:|:--------------------------:|:-:|:------------------------:|:-:|:-------------------------------:|:------------------------------------:|:----------------------------------------:|
|真实数据模式|√|             √              |√|            √             |√|                √                |                  √                   |                    √                     |
|统计数据模式|√|             √              |√|            √             |√|                √                |                  √                   |                    √                     |
|MD5 模式|√|             √              |√|            √             |√|                √                |                  √                   |                    √                     |

**个性表头**：

统计量有 4 种：最大值（max）、最小值（min）、平均值（mean）和 L2-范数（L2 norm）。

|dump 数据模式|Cosine (tensor 余弦相似度)|EucDist (tensor 欧氏距离)|MaxAbsErr (tensor 最大绝对误差)|MaxRelativeErr (tensor 最大相对误差)|One Thousandth Err Ratio (tensor 相对误差小于千分之一的比例)|Five Thousandth Err Ratio (tensor 相对误差小于千分之五的比例)| NPU 和 Bench 的统计量绝对误差 (max, min, mean, L2 norm) diff | NPU 和 Bench 的统计量相对误差 (max, min, mean, L2 norm) RelativeErr | NPU 和 Bench 的统计量 (max, min, mean, L2 norm) |NPU MD5 (NPU 数据 CRC-32 值)|BENCH MD5 (bench 数据 CRC-32 值)| Requires_grad Consistent (计算梯度是否一致) | Result (比对结果) |Err_message (错误信息提示)|NPU_Stack_Info (堆栈信息)| Data_Name ([NPU真实数据名，Bench真实数据名]) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---------------------------------------------------:|:----------------------------------------------------------:|:------------------------------------------:|:---:|:---:|:-----------------------------------:|:-------------:|:---:|:---:|:---------------------------------:|
|真实数据模式|√|√|√|√|√|√|                                                     |                                                            |                     √                      |||                  √                  | √ |√|√|                 √                 |
|统计数据模式|||||||                          √                          |                             √                              |                     √                      |||                  √                  |       √       |√|√|                                   |
|MD5 模式|||||||                                                     |                                                            |                                            |√|√|                  √                  |      √        |√|√|                                   |

#### 比对指标计算公式

$N$: NPU侧Tensor

$B$: Bench侧Tensor

RE(Relative Error, 相对误差): $\vert\frac {N-B} {B}\vert$

真实数据模式：

Cosine: $\frac {{N}\cdot{B}} {{\vert\vert{N}\vert\vert}_2{\vert\vert{B}\vert\vert}_2}$

EucDist: ${\vert\vert{A-B}\vert\vert}_2$

MaxAbsErr: $max(\vert{N-B}\vert)$

MaxRelativeErr: $max(RE)$

One Thousandth Err Ratio: $\frac {\sum\mathbb{I}(RE<0.001)} {size(RE)}$

Five Thousandth Err Ratio: $\frac {\sum\mathbb{I}(RE<0.005)} {size(RE)}$

统计数据模式：

Max diff: $max(N)-max(B)$

Min diff: $min(N)-min(B)$

Mean diff: $mean(N)-mean(B)$

L2 Norm diff: $l2norm(N)-l2norm(B)$

MaxRelativeErr: $\vert\frac{max(N)-max(B)}{max(B)}\vert*100\%$

MinRelativeErr: $\vert\frac{min(N)-min(B)}{min(B)}\vert*100\%$

MeanRelativeErr: $\vert\frac{mean(N)-mean(B)}{mean(B)}\vert*100\%$

NormRelativeErr: $\vert\frac{l2norm(N)-l2norm(B)}{l2norm(B)}\vert*100\%$

#### 比对结果（Result）

比对结果分为三类：pass、warning和error，优先级error > warning > pass

在比对结果中的Err_message列呈现比对结果标记的原因，具体含义如下：

error标记情况：

1. 一个API或模块的NPU的最大值或最小值中存在 nan/inf/-inf，如果Bench指标存在相同现象则忽略（真实数据模式、统计数据模式）。
2. 一个API或模块的One Thousandth Err Ratio的input/parameters > 0.9同时output < 0.6（真实数据模式）（仅标记output）（使用输入进行计算）。
3. 一个API或模块的input的norm值相对误差 < 0.1 且 output 的norm值相对误差 > 0.5（统计数据模式）（仅标记output）（使用输入进行计算）。
4. 一个API或模块的Requires_grad（计算梯度）不一致（真实数据模式、统计数据模式）。
5. 一个API或模块的非Tensor标量参数不一致（真实数据模式、统计数据模式）。
6. 一个API或模块的CRC-32值不一致（md5模式）。
7. 一个API或模块的dtype不一致（真实数据模式、统计数据模式）。
8. 一个API或模块的shape不一致（真实数据模式、统计数据模式）

warning标记情况：

1. 一个API或模块的output的norm值相对误差是 input/parameters 的norm值相对误差的10倍（统计数据模式）（仅标记output）（使用输入进行计算）。
2. 一个API或模块的Cosine的input/parameters > 0.9且input/parameters - output > 0.1（真实数据模式）（仅标记output）（使用输入进行计算）。
3. 一个API或模块的参数未匹配（md5模式）。
4. 统计数据模式下，未匹配到对应的Bench数据。
5. 真实数据模式下，已匹配到Bench且NPU侧有文件名，但Bench侧的 `data_name` 为空或对应的 `.pt` 文件不存在。

特殊场景：

1. 输入存在占位的API，涉及到使用输入进行计算的指标规则不适用，包括：['_reduce_scatter_base', '_all_gather_base', 'all_to_all_single', 'batch_isend_irecv']
2. 冗余API，所有指标不适用，包括：['empty', 'empty_like', 'numpy', 'to', 'setitem', 'empty_with_format', 'new_empty_strided', 'new_empty', 'empty_strided']
3. 真实数据模式下，若只有一侧的 `data_name` 为 `N/A`，则提示 `No matching tensor data found between NPU and Bench.`。该提示表示数据项未匹配，不代表磁盘上的文件缺失。

#### 计算精度评价指标分析

1. Cosine：通过计算两个向量的余弦值来判断其相似度，数值越接近于 1 说明计算出的两个张量越相似，实际可接受阈值为大于 0.99。在计算中可能会存在 nan，主要由于可能会出现其中一个向量为 0。

2. EucDist：通过计算两个向量的欧氏距离来判断其相似度，定义为多维空间中两个点之间的绝对距离。数值越接近0，张量越相似，数值越大，差异越大。

3. MaxAbsErr：当最大绝对误差越接近 0 表示其计算的误差越小，实际可接受阈值为小于 0.001。

4. MaxRelativeErr：当最大相对误差越接近 0 表示其计算的误差越小。

   当 dump 数据中存在 0 或 nan 时，比对结果中最大相对误差则出现 inf 或 nan 的情况，属于正常现象。

5. One Thousandth Err Ratio（相对误差小于千分之一的元素比例）、Five Thousandth Err Ratio（相对误差小于千分之五的元素比例）精度指标：是指 NPU 的 Tensor 中的元素逐个与对应的标杆数据对比，相对误差小于千分之一、千分之五的比例占总元素个数的比例。除上述针对 One Thousandth Err Ratio 的 error 标记规则（input/parameters > 0.9 且 output < 0.6）外，这两个指标仅作为精度下降趋势的参考。

#### 自定义标签比对结果分析

自定义标签比对结果文件内，标签配对行的"NPU Name"与"Bench Name"列均带标签前缀（如`(attn)Module.xxx.forward.0.input.0`），未打标签的行无标签前缀，行按照dump序（执行顺序）排列。结果文件表头与其他场景相同，各列含义请参见[指标说明](#指标说明)。

关键字段说明如下：
![自定义标签比对结果文件的关键字段表格，NPU Name与Bench Name列带标签前缀](../../figures/custom_tag_comparison.png)

| 字段 | 说明 |
| --- | --- |
| NPU Name / Bench Name | 条目名。标签配对行带`(标签名)`前缀，可通过前缀识别标签配对行；单侧出现的条目，NPU侧保留可见（另一侧名称及数据列为N/A），Bench侧不进结果表，在比对日志中告警。 |
| Result | 比对结果，判定标准与普通比对一致，请参见[比对结果（Result）](#比对结果result)。 |
| Err_message | 错误信息提示。常见提示与普通比对一致；标签相关告警输出在比对日志中。 |

## 多卡数据汇总功能介绍

### 功能说明

本功能是将多卡比对场景的比对结果，进行通信算子数据提取和汇总，输出整理好的通信算子多卡比对精度表。<br>
使用场景为：<br>
已完成精度比对，获得多卡精度比对结果，但是通信算子数据分布在多个结果文件中，不利于精度问题的分析。通过此功能，可以汇总多卡通信算子数据，减少问题定位时间。

### 注意事项

- 不支持MD5比对结果。

- 仅支持输入xlsx格式的compare比对结果，不支持csv格式的compare比对结果。

### 命令格式

```bash
msprobe merge_result -i <input_dir> -o <output_dir> -config <config-path>
```

### 参数说明

| 参数名                 | 可选/必选 | 说明                                                                                                                |
| --------------------- | -------- |-------------------------------------------------------------------------------------------------------------------|
| -i或--input_dir      | 必选     | 多卡比对结果存盘目录，即使用compare比对的结果输出目录，str类型。所有比对结果应全部为真实数据比对结果或统计数据比对结果，否则可能导致汇总数据不完整。                                   |
| -o或--output_dir     | 必选     | 数据提取汇总结果存盘目录，str类型。文件名称基于时间戳自动生成，格式为：`multi_ranks_compare_merge_{timestamp}.xlsx`。<br>提示：output目录下与结果文件同名的文件将被删除覆盖。 |
| -config或--config-path | 必选     | 指定需要汇总数据的API和比对指标的yaml文件路径，str类型。<br>yaml文件详细介绍见下文“**yaml文件说明**”。                                                 |

**yaml文件说明**

以config.yaml文件名为例，配置示例如下：

```yaml
api:
- Distributed.all_reduce
- Distributed.all_gather_into_tensor
compare_index:
- Max diff
- L2norm diff
- MeanRelativeErr
```

| 参数名        | 说明                                                         |
| ------------- | ------------------------------------------------------------ |
| api           | 表示需要汇总的API或module名称。如果没有配置，工具会提示报错。<br>api名称配置格式为：`{api_type}.{api_name}.{API调用次数}.{前向反向}`<br>须按顺序配置以上四个字段，可按如下组合配置：<br/>&#8226; {api_type}<br/>&#8226; {api_type}.{api_name}<br/>&#8226; {api_type}.{api_name}.{API调用次数}<br/>&#8226; {api_type}.{api_name}.{API调用次数}.{前向反向}<br/>这里的api指代API或module。 |
| compare_index | 表示需要汇总的比对指标。compare_index需为dump_mode对应比对指标的子集。如果没有配置，工具将根据比对结果自动提取dump_mode对应的全部比对指标进行汇总。<br>统计数据模式比对指标：Max diff、Min diff、Mean diff、L2norm diff、MaxRelativeErr、MinRelativeErr、MeanRelativeErr、NormRelativeErr、Requires_grad Consistent<br>真实数据模式比对指标：Cosine、EucDist、MaxAbsErr、MaxRelativeErr、One Thousandth Err Ratio、Five Thousandth Err Ratio、Requires_grad Consistent |

### 使用示例

```bash
msprobe merge_result -i ./input_dir -o ./output_dir -config ./config.yaml
```

### 输出说明

在配置的输出路径中，生成.xlsx后缀的文件，文件名称基于时间戳自动生成，格式为：multi_ranks_compare_merge_{timestamp}.xlsx。

### 输出结果文件说明

多卡数据汇总结果如下所示：

![merge_result](../../figures/merge_result.png)

1. NPU Name列表示API或module名称。
2. rank*列为多卡数据。
3. 不同比对指标的数据通过不同sheet页呈现。
4. 如果一个API或module在某张卡上找不到数据，汇总结果中将空白呈现。
5. 如果比对指标值为N/A、unsupported、Nan，表示无法计算该比对指标值，汇总结果将以“NPU:'NPU max值' Bench:'Bench max值'”呈现。
6. 针对图示案例，此处NPU:N/A、Bench:N/A表示output为None。

<br>
如何基于group信息查看分组数据：

以Distributed.all_reduce.0.forward为例。这个API将多卡数据规约操作输出为一个group内的规约结果，同一个group内的输出保持一致。<br>这个API中，rank0-3为一个group，Distributed.all_reduce.0.forward.input.group展示为tp-0-1-2-3，rank0-3输出一致；rank4-7为一个group，展示为tp-4-5-6-7，rank4-7输出一致。<br>group除了这种形式，还有如[0, 1, 2, 3]的呈现形式。

<br>
常见通信API预期结果：

1. Distributed.all_gather：多卡数据汇总，每张卡输入可以不一致，同group内输出一致，输出是张量列表。
2. Distributed.all_gather_into_tensor：多卡数据汇总，每张卡输入可以不一致，同group内输出一致，输出是张量。
3. Distributed.all_reduce：多卡数据规约操作，每张卡输入可以不一致，同group内输出一致，为规约结果。
4. Distributed.reduce_scatter：多卡数据规约操作，每张卡输入可以不一致，输出为group内规约结果的不同部分，输入是张量列表。
5. Distributed.reduce_scatter_tensor：多卡数据规约操作，每张卡输入可以不一致，输出为group内规约结果的不同部分，输入是张量。
6. Distributed.broadcast：输入为要广播的数据，输出为广播后的数据。
7. Distributed.isend：点对点通信，输入为要发送的数据，输出为发送的数据。
8. Distributed.irecv：点对点通信，输入为原数据，输出为接收的新数据。
9. Distributed.all_to_all_single：输出数据为所有卡上的数据切分后合并的结果。

## 附录

### 自定义映射文件（data_mapping）

文件名格式：*.yaml，*为文件名，可自定义。

文件内容格式：

```yaml
# API
{api_type}.{api_name}.{API调用次数}.{前向反向}.{input/output}.{参数序号}: {api_type}.{api_name}.{API调用次数}.{前向反向}.{input/output}.{参数序号}
# 模块
{Module}.{module_name}.{前向反向}.{index}.{input/output}.{参数序号}: {Module}.{module_name}.{前向反向}.{index}.{input/output}.{参数序号}
```

冒号左侧和右侧分别为PyTorch框架不同版本或不同芯片环境的API的名称和module模块名称。

API和模块名称请从《[PyTorch场景精度数据采集](../dump/pytorch_data_dump_instruct.md)》中的dump.json文件获取。

文件内容示例：

```yaml
# API
NPU.npu_fusion_attention.4.forward.input.0: NPU.npu_fusion_attention.4.forward.input.0
# 模块
Module.module.language_model.embedding.word_embedding.VocabParallelEmbedding.forward.0.input.0: Module.module.language_model.embedding.word_embedding.VocabParallelEmbedding.forward.0.input.0
```

当dump.json文件中存在“data_name”字段时，API和模块名称为data_name字段去掉文件后缀，如下图红框处所示：

![pt_dump](../../figures/pt_dump.png)

当dump.json文件中不存在“data_name”字段时，名称的拼写规则如下：

input_args、input_kwargs和output使用统一的命名规则，当值是list类型时，名称后面添加'.{index}'，当值类型是dict类型时，名称后面加'.{key}'，当值类型是具体Tensor或null或int或float或bool或空list/dict等时，命名结束。

以下面API的dump文件为例：

```yaml
  "Functional.max_pool2d.0.forward": {
   "input_args": [
    {
     "type": "torch.Tensor",
     "dtype": "torch_float32",
     "shape": [
      1,
      64,
      14,
      14
     ],
     "Max": xxx,
     "Min": xxx,
     "Mean": xxx,
     "Norm": xxx,
     "requires_grad": true
    },
    {
     "type": "int",
     "value": 3
    },
    {
     "type": "int",
     "value": 2
    },
    {
     "type": "int",
     "value": 1
    },
    {
     "type": "int",
     "value": 1
    }
   ],
   "input_kwargs": {
    "ceil_mode": {
     "type": "bool",
     "value": false
    },
    "return_indices": {
     "type": "bool",
     "value": false
    }
   },
   "output": [
    {
     "type": "torch.Tensor",
     "dtype": "torch.float32",
     "shape": [
     1,
     64,
     7,
     7
     ],
     "Max": xxx,
     "Min": xxx,
     "Mean": xxx,
     "Norm": xxx,
     "requires_grad": true
    }
   ]
  }
```

初始名称为Functional.max_pool2d.0.forward，input_args是list，长度为5，第0项后面是Tensor，命名结束；第1-4项后面均是int，命名结束；按照顺序命名为

```ColdFusion
Functional.max_pool2d.0.forward.input.0
Functional.max_pool2d.0.forward.input.1
Functional.max_pool2d.0.forward.input.2
Functional.max_pool2d.0.forward.input.3
Functional.max_pool2d.0.forward.input.4
```

input_kwargs是dict，key是ceil_mode、return_indices，值均是bool，命名结束；命名为

```ColdFusion
Functional.max_pool2d.0.forward.input.ceil_mode
Functional.max_pool2d.0.forward.input.return_indices
```

output是list，长度为1，第0项后面是Tensor，命名结束；按照顺序命名为

```ColdFusion
Functional.max_pool2d.0.forward.output.0
```

综上，生成的op_name为

```ColdFusion
Functional.max_pool2d.0.forward.input.0
Functional.max_pool2d.0.forward.input.1
Functional.max_pool2d.0.forward.input.2
Functional.max_pool2d.0.forward.input.3
Functional.max_pool2d.0.forward.input.4
Functional.max_pool2d.0.forward.input.ceil_mode
Functional.max_pool2d.0.forward.input.return_indices
Functional.max_pool2d.0.forward.output.0
```

### 自定义映射文件（cell_mapping）

文件名格式：\*.yaml，*为文件名，可自定义。

可**通过模块的名称映射**和**通过模块名称中的字符串映射**两种格式定义映射文件的内容。<br>
两种格式可以在同一文件中配置，若同时配置了下面两种格式，且配置的是同一个模块，则使用模块的名称映射。

**通过模块的名称映射**

截取模块名称中的{module_name}.{class_name}进行映射，如下格式：

```yaml
{module_name}.{class_name}: {module_name}.{class_name}
```

冒号左侧为NPU环境下模块的{module_name}.{class_name}，冒号右侧为CPU、GPU或NPU环境下模块的{module_name}.{class_name}。

- {module_name}.{class_name}从dump module模块级.npy文件名获取，命名格式为：<br>
Module.{module_name}.{class_name}.{forward/backward}.{index}.{input/output}.{参数序号/参数名}<br>
或<br>
Module.{module_name}.{class_name}.parameters_grad.{parameter_name}

文件内容示例：

```yaml
fc2.Dense: fc2.Linear
conv1.Conv2d: conv3.Conv2d
```

**通过cell模块名称中的字符串映射**

截取模块名称中的{module_name}.{class_name}任意字符串进行映射，如下格式：

```yaml
{target_str1}: {golden_str1}
{target_str2}: {golden_str2}
```

文件内容示例：

```yaml
MindSpeedTELayerNormColumnParallelLinear: TELayerNormColumnParallelLinear
RowParallelLinear: TERowParallelLinear
```

仅对{module_name}.{class_name}中第一次出现的字符串进行映射匹配。
