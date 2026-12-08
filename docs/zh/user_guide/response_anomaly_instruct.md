# 推理异常检测

本文档介绍 msProbe 推理异常检测工具（Response Anomaly）的使用前准备、默认模式（纯 Token 序列）、兼容模式（传统 `topk_logprobs`）以及接口说明，适用于需要在 vLLM 等推理服务中实时或离线检测输出崩溃类异常的开发者与测试人员。

## 1. 简介

推理异常检测（Response Anomaly）是由 msProbe 提供的在线/离线推理输出异常检测工具，在无侵入、零参照知识的条件下实时感知企业级 GenAI 推理服务中出现的输出崩溃类故障。模块支持 **默认模式**（纯 Token 序列）与 **兼容模式**（传统 `topk_logprobs`）两条检测路径（下文分别简称“默认模式”与“兼容模式”）。

**功能特点**

- **默认模式**（纯 Token 序列）：无需采集 `topk_logprobs`，也无需外部配置文件或离线词表生成脚本。仅凭生成的 Token ID 序列与模型分词器，即可通过内置规则和评分模型开箱识别生僻字/UTF-8 乱码与重复/兜圈推理；同时自动识别思考结束边界，并自动跳过主流协议中成对闭合的工具调用（`tool_call`）区间。
- **兼容模式**（传统 `topk_logprobs`）：显式传入非空 `topk_logprobs` 时，沿用基于 token 与概率分布滑窗的检测算法，识别生僻字、乱码、重复及 `NaN`/`Inf` 异常。
- **灵活接入方式**：提供单次或批量调用的便捷函数 `analyze_output_anomaly`，以及支持长驻服务初始化并长期复用的 `ILLDetector` 类。

默认模式下的初始化耗时、单请求检测耗时与批量吞吐参考数据，请参见[推理异常检测工具性能基线报告](../baseline/response_anomaly_baseline.md)。

## 2. 使用前准备

**环境准备**

安装 msProbe 工具，详情请参见《[msProbe 安装指南](../install_guide/msprobe_install_guide.md)》。

**默认模式准备**

准备被测模型的分词器（支持可信的本地模型目录路径、`tokenizer.json` 文件路径，或推理进程中已加载的内存分词器实例），用于解析模型词表；传入本地模型目录或分词器文件前，请确保其来源安全可信。工具已内置重复检测规则与生僻字评分模型，无需外部阈值配置或手动生成词表映射文件。

**兼容模式准备**

仅在使用兼容模式时需配置以下文件（已为 DeepSeek-V3、GLM-4、Qwen3 内置默认配置）：

1. [config.yaml](../../../python/msprobe/response_anomaly/configs/config.yaml) 配置检测算法阈值。

   ```yaml
   # 全局配置
   window_size: 128
   stride: 64

   # rare-character 生僻字
   rare_character:
     explogp_sum_thresh: 0.4  # 单token topk的logprob exp总和，当小于阈值时，则可能为生僻字
     category_thresh: 2  # 单token的topk的类别统计，与explogp_sum_thresh综合判定
     top1_logp_thresh: -6 # 当没有词表信息时，使用top1 的logp进行判定

   # garbled 乱码
   garbled:
     top1_logp_thresh: -5 # 当window_ratio比例符合，但加上类别检测后其比例不符合时，如果其logprob超过该阈值，也可考虑为乱码
     window_ratio: 0.2 # 满足条件的字符占序列长度的比例
     window_thresh: 0 # 当检出乱码的窗口数超过该阈值，则直接退出，报乱码异常。当为0时，即只要有一个窗口检出乱码即退出上报

   # repetition 重复
   repetition:
     trajectory:   # 轨迹检测 N-gram
       n: 3
       distinct_n_thresh: 0.2  # n-gram阈值
       logp_thresh: -0.2  # top1的logprob阈值

     acf:
       acf_threshold: 0.65  # 自相关阈值
       logp_thresh: -0.2  # top1的logprob阈值

     single_window_thresh: 14  # 当只有一个方法检出时，检出重复的窗口数须大于该阈值才会上报退出，可根据需要修改
     multi_window_thresh: 2  # 当acf和trajectory两个方法同时检出时，检出重复的窗口数须大于该阈值才会上报退出，可根据需要修改
   ```

2. 配置 `mtype_config.json` 和 `token_id` 与字符类别的映射文件。

   - `mtype_config.json` 主要保存模型名称和对应的 BOS、EOS 的 `token_id`，用于后续检测中交叉验证用户调用的模型。
   - `token_id` 与字符类别的映射文件主要保存模型 `token_id` 对应的类别，用于后续生僻字和乱码的检测。

   > [!NOTE]
   >
   > msProbe 提供了 deepseekv3、glm4、qwen3 模型的 [mtype_config.json](../../../python/msprobe/response_anomaly/configs/mtype_config.json) 文件和 `token_id` 与字符类别的映射文件（[deepseekv3_128000.json](../../../python/msprobe/response_anomaly/token2category/deepseekv3_128000.json)、[glm-4-7_151329.json](../../../python/msprobe/response_anomaly/token2category/glm-4-7_151329.json)、[qwen3-30b-a3b_151643.json](../../../python/msprobe/response_anomaly/token2category/qwen3-30b-a3b_151643.json)），若用户使用的是其他模型，可使用以下命令生成对应文件。请确保传入的本地模型目录来源安全可信；`gen_model_config.py` 固定以 `trust_remote_code=False` 离线加载内置分词器，不执行模型目录中的自定义分词代码。

   ```bash
   # 进入工具所在路径
   cd /{msprobe_install_path}/msprobe/response_anomaly/tools
   # 执行如下脚本
   python gen_model_config.py --model-path /home/Qwen3-30B-A3B --model-name Qwen3-30B-A3B
   ```

   | 参数 | 可选/必选 | 说明 |
   | :--- | :--- | :--- |
   | `--model-path` | 必选 | 模型所在路径。 |
   | `--model-name` | 可选 | 模型名称，决定映射文件的命名和 `mtype_config.json` 里的 key；未指定时默认取 `--model-path` 的末级目录名（若目录名与实际模型名称不一致，请显式指定），格式如下：<br>&#8226; 命名规范：模型名称分隔符请选择 `-_.`，如 `Qwen3-30B-A3B`、`glm-4.7-FP8`。<br>&#8226; msProbe 会将模型名称转为小写，并将模型名称中符号 `-_.` 均转为 `-`。<br>&#8226; 请与后续 [analyze_output_anomaly](#51-analyze_output_anomaly) 接口的 `model_configs` 参数传入的模型名称保持一致。 |

   成功执行脚本后，生成的 `mtype_config.json` 会直接替换 `response_anomaly/configs` 目录下原本的文件内容，`token_id` 与字符类别的映射文件会生成在 `response_anomaly/token2category` 目录下。

## 3. 默认模式（纯 Token 序列）

**功能说明**

默认模式仅依赖模型生成的 Token ID 序列与对应分词器词表，使用内置规则与模型识别以下输出异常：

- **生僻字 / 乱码（`ill_type = 1`）**：基于增量 UTF-8 解码与内置 GBDT 字符统计模型，识别截断乱码字节、罕见生僻字及异常跨语种突兀字符。
- **重复生成 / 兜圈推理（`ill_type = 3`）**：结合精确周期循环、超长单字符连击、滚动 N-gram 与 MinHash 句级重复检测重复生成与无效绕圈。
- **多异常触发仲裁**：当两类异常在同一条输出序列中均触发时，返回更早触发（最小 `fired_at`）的异常结果；若触发位置相同，优先返回生僻字/乱码异常（`ill_type = 1`）。
- **自动边界与工具调用处理**：
  - 自动从分词器识别思考结束标记，区分思考与回答阶段。
  - 自动跳过主流协议（Qwen、GLM、DeepSeek 含 DSML、Kimi-K2/K3、Llama 等）中起止标记成对闭合的工具调用（`tool_call`）区间，并保持原始 1-based `fired_at` 坐标；未闭合的工具调用区间仍照常执行检测。
  - 显式 `<think>...</think>` 等思考块本身正常参与异常检测，块内出现的 `tool_call` 标记视为思维链文本引用，不作为工具调用跳过。
  - 在同一次送检序列内，跨已跳过的工具调用保留已完成句子的复述历史，用于识别长程自省兜圈；当同一闭合工具调用在无其他输出间隔下连续完全重复达到 32 次时，作为兜底上报重复异常（不同参数的批量工具调用及不含反思特征的固定过渡语不作为异常上报）。

**使用示例**

1. 便捷函数入口 `analyze_output_anomaly`（无需开启 `logprobs`，支持单条或批量 token 序列，以下高亮行为需在推理脚本中添加的代码）：

   ```diff
    from vllm import LLM, SamplingParams
   +from msprobe.response_anomaly import analyze_output_anomaly

    # 定义输入提示
    prompts = "Hello, my name is"

    # 设置采样参数（无需采集 logprobs）
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
    model_path = "/home/Qwen3-30B-A3B"

    # 初始化模型
    llm = LLM(model=model_path)

    # 执行推理
    outputs = llm.generate(prompts, sampling_params)

   +tokens = outputs[0].outputs[0].token_ids
   +# 默认返回 [[is_ill, ill_type]]；传入 return_detail=True 可获取包含 fired_at 与 reason 的 DetectionResult 列表
   +result = analyze_output_anomaly([tokens], model_path)
   +print(f"is_ill:{result[0][0]},ill_type:{result[0][1]}")
   ```

2. 长驻推理服务高频检测场景，建议在初始化阶段创建一次 `ILLDetector` 实例并长期复用（支持传入可信的本地模型目录、`tokenizer.json` 路径或内存中的 `llm.get_tokenizer()`）：

   ```python
   from msprobe.response_anomaly import ILLDetector

   detector = ILLDetector("/home/Qwen3-30B-A3B")

   # 单条检测：返回 DetectionResult
   res = detector.detect(outputs[0].outputs[0].token_ids)
   print(res.is_ill, res.ill_type, res.fired_at, res.reason)

   # 批量检测：默认返回 [[is_ill, ill_type], ...]；传入 return_detail=True 返回 DetectionResult 列表
   results = detector.run([out.token_ids for out in outputs[0].outputs], return_detail=True)
   for item in results:
       print(item.is_ill, item.ill_type, item.fired_at, item.reason)
   ```

> [!NOTE]
>
> 传入本地模型目录或分词器文件路径时，请确保其来源安全可信。当目录下不含 `tokenizer.json` 而回退调用 `AutoTokenizer.from_pretrained` 时，工具固定以 `trust_remote_code=False` 离线加载，不执行自定义分词代码；若被测模型依赖自定义分词代码，请直接传入已在推理进程中加载的内存分词器实例（如 `llm.get_tokenizer()`）。

示例接口说明：

- [analyze_output_anomaly](#51-analyze_output_anomaly)：单次或批量推理输出异常检测函数入口。
- [ILLDetector](#52-illdetector)：封装分词器词表与检测逻辑的可复用检测器类。

更多接口详情请参见 [5. 接口介绍](#5-接口介绍) 章节。

**输出说明**

`analyze_output_anomaly` 与 `detector.run` 默认返回二维列表 `[[is_ill, ill_type], ...]`，示例 1 执行后的打印输出如下（以正常输出为例）：

```text
is_ill:False,ill_type:0
```

调用单条接口 `detector.detect` 时返回单个 [DetectionResult](#53-detectionresult) 对象；在批量接口中传入 `return_detail=True` 时返回 `DetectionResult` 列表（`List[DetectionResult]`）。示例 2 检出重复异常时的打印输出示例如下：

```text
True 3 192 vllm[32,2000]x3
```

默认模式下各输出字段含义：

- `is_ill`：`True` 表示存在异常，`False` 表示正常。
- `ill_type`：`0` 表示正常，`1` 表示生僻字或 UTF-8 乱码，`3` 表示重复生成或兜圈推理。
- `fired_at`：首次触发告警的检查点前缀长度（1-based token 数），正常时为 `-1`。
- `reason`：命中的具体规则描述，正常时为空字符串 `""`。

## 4. 兼容模式（传统 topk_logprobs）

**功能说明**

当调用方显式传入非空 `topk_logprobs` 时，工具采用兼容模式，沿用基于 token 与概率分布滑窗的检测算法，支持识别以下异常：

- **生僻字（`ill_type = 1`）**：偶发性输出无意义字符，且不符合上下文语境。
- **乱码（`ill_type = 2`）**：模型持续输出生僻字，明显胡言乱语，文本无意义，无法正常对话。
- **重复（`ill_type = 3`）**：基于轨迹 N-gram 与自相关（ACF）滑窗检测重复输出相同内容。
- **NaN Value（`ill_type = 4`）**：`logprobs` 出现 `nan`/`inf` 值。

> [!NOTE]
>
> 兼容模式下当 `logprobs` 出现 `nan`/`inf` 值时，会直接返回 NaN Value（`ill_type = 4`），表明此时模型推理已经出现异常，不再做生僻字、乱码、重复的异常检测。

**使用示例**

完成 [2. 使用前准备](#2-使用前准备) 中的兼容模式配置后，在推理应用脚本中显式采集并传入 `topk_logprobs`（以下高亮行为需在推理脚本中添加的代码）：

```diff
 from vllm import LLM, SamplingParams
+from msprobe.response_anomaly import analyze_output_anomaly

 # 定义输入提示
 prompts = "Hello, my name is"

 # 设置采样参数
 topk = 20  # 采集 topk logprobs
 sampling_params = SamplingParams(temperature=0.8, top_p=0.95, logprobs=topk, prompt_logprobs=1)

 # 初始化模型
 llm = LLM(model="/home/Qwen3-30B-A3B")

 # 执行推理
 outputs = llm.generate(prompts, sampling_params)

+topk_logprobs = [
+    {token_id: logprobs[token_id].logprob for token_id in logprobs}
+    for logprobs in outputs[0].outputs[0].logprobs
+]
+tokens = outputs[0].outputs[0].token_ids
+model_configs = "Qwen3-30B-A3B"
+# 调用接口，执行推理异常检测
+result = analyze_output_anomaly([topk_logprobs], [tokens], [model_configs])
+# 打印输出异常检测结果
+print(f"is_ill:{result[0][0]},ill_type:{result[0][1]}")
```

**输出说明**

执行完成后，`analyze_output_anomaly` 默认返回二维列表 `[[is_ill, ill_type], ...]`，上述示例打印输出如下（以正常输出为例）：

```text
is_ill:False,ill_type:0
```

兼容模式下各输出字段含义：

- `is_ill`：`True` 表示存在异常，`False` 表示正常。
- `ill_type`：`0` 表示正常，`1` 表示生僻字，`2` 表示乱码，`3` 表示重复，`4` 表示 NaN Value。
- 若通过 `ILLDetector` 调用 `detector(...)` 返回单个 [DetectionResult](#53-detectionresult)，或在 `run(...)` 中传入 `return_detail=True` 返回 `DetectionResult` 列表，兼容模式下 `fired_at` 恒为 `-1`，`reason` 恒为空字符串 `""`。

## 5. 接口介绍

### 5.1 analyze_output_anomaly

**功能说明**

实时检测推理过程中可能出现的异常响应。省略 `topk_logprobs` 时采用默认模式执行检测；显式传入非空 `topk_logprobs` 时按兼容模式的滑窗检测算法执行（单条请求为 `None` 或 `[]` 时按历史兼容语义直接返回正常）。

**函数原型**

```python
# 1) 默认模式原型（无需 logprobs）
analyze_output_anomaly(tokens, model_configs, *, return_detail=False)

# 2) 兼容模式原型（兼容已有调用方式）
analyze_output_anomaly(topk_logprobs, tokens, model_configs)
```

**参数说明**

- **`tokens`** (`Sequence[int]` | `Sequence[Sequence[int]]` | `np.ndarray`)：必选，单条 1 维输出 `token_ids` 序列或 2 维批量序列。
- **`model_configs`** (`str` | `os.PathLike` | tokenizer 对象 | `List[Any]`)：
  - **默认模式下必选**：可传可信的本地模型目录路径、`tokenizer.json` 文件路径或内存分词器对象（如 `llm.get_tokenizer()`，依赖自定义分词代码的模型请传内存分词器对象）；传入单值时自动作用于整个批次。
  - **兼容模式下可选**：与 `--model-name` 配置的模型名称保持一致。传入单个模型名称（如 `'Qwen3-30B-A3B'`）时自动作用于整个批次；也可按批次长度 `n` 传入列表（如 3 条请求传入 `['Qwen3-30B-A3B'] * 3`，或为不同请求分别指定模型名称）。
- **`topk_logprobs`** (`List[Optional[List[Dict[int, float]]]]`，可选)：兼容模式参数，每条请求采集的 topk logprobs。仅**省略**该参数时走默认模式；显式传入时进入兼容模式：单条请求非空时执行滑窗检测，单条元素为 `None` 或 `[]` 时按历史兼容语义直接返回正常（不会回退默认模式），整批传入 `None` 将抛出 `TypeError`。
- **`return_detail`** (`bool`，可选，默认 `False`)：为 `False` 时返回 `[[is_ill, ill_type], ...]`；为 `True` 时返回 `List[DetectionResult]`。

> [!NOTE]
>
> 在兼容模式下当输入为单请求数据时，需要在 `topk_logprobs` 与 `tokens` 外部嵌套一层 List。在默认模式下传入单条 1 维 `tokens` 序列时内部会自动包装为单元素批次。

**返回值说明**

默认返回格式：`[[is_ill, ill_type], ...]`（`return_detail=True` 时返回 `[DetectionResult(...), ...]`）。

每个请求包含：

- **`is_ill`**：`bool` 类型，是否异常，`True` 为异常，`False` 为正常。
- **`ill_type`**：`int` 类型，异常类型（按检测模式区分）：
  - 默认模式：`0` 表示正常，`1` 表示生僻字或 UTF-8 乱码，`3` 表示重复生成或兜圈推理。
  - 兼容模式：`0` 表示正常，`1` 表示生僻字，`2` 表示乱码，`3` 表示重复，`4` 表示 NaN Value。

**调用示例**

请参见 [3. 默认模式（纯 Token 序列）](#3-默认模式纯-token-序列) 与 [4. 兼容模式（传统 topk_logprobs）](#4-兼容模式传统-topk_logprobs) 中的使用示例。

### 5.2 ILLDetector

**功能说明**

封装分词器词表与检测逻辑的可复用检测器类，适合在推理服务初始化阶段实例化并长期复用。

**函数原型**

```python
# 方式一：默认模式初始化
detector = ILLDetector(model_or_tokenizer)

# 方式二：兼容模式配置路径初始化
detector = ILLDetector(
    config_path="./configs/config.yaml",
    mtype_path="./configs/mtype_config.json",
    tk2cat_path="./token2category/",
)
```

**参数说明**

- **`model_or_tokenizer`**：默认模式初始化参数，支持可信的本地模型目录路径、`tokenizer.json` 文件路径或内存分词器对象（依赖自定义分词代码的模型请传入内存分词器对象）。
- **`config_path`** / **`mtype_path`** / **`tk2cat_path`**：可选，兼容模式下的阈值配置文件、模型元信息文件与词表类别映射目录路径（三者均未传且当前工作目录同时存在默认三件套时读取工作目录，其余未传路径回退包内置默认配置）。

**返回值说明**

`detector` 是 `ILLDetector` 类的实例对象，提供以下方法执行单条或批量异常检测：

- 默认模式：
  - `detect(tokens) -> DetectionResult`：检测单条序列。
  - `run(tokens, return_detail=False)`：检测批量序列。
- 兼容模式：
  - `detector(topk_logprobs, tokens, model_config=None) -> DetectionResult`：检测单条请求。
  - `run(topk_logprobs, tokens, model_configs=None)`：检测批量请求。

> [!TIP]
>
> 首次词表构建耗时集中在进程启动期，建议长驻服务在初始化阶段创建并复用 `ILLDetector` 实例（`detect` 与 `run` 均无状态且可安全重复调用）。

**调用示例**

请参见 [3. 默认模式（纯 Token 序列）](#3-默认模式纯-token-序列) 中的使用示例。

### 5.3 DetectionResult

**功能说明**

单条输出序列异常检测的结构化结果数据类。

**类型定义**

```python
@dataclass
class DetectionResult:
    is_ill: bool = False
    ill_type: int = 0
    fired_at: int = -1
    reason: str = ""
```

**属性说明**

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| **`is_ill`** | `bool` | 是否检测到异常，`True` 为异常，`False` 为正常。 |
| **`ill_type`** | `int` | 异常类别编码：<br>&#8226; 默认模式：`0` 正常、`1` 生僻字或 UTF-8 乱码、`3` 重复生成或兜圈推理。<br>&#8226; 兼容模式：`0` 正常、`1` 生僻字、`2` 乱码、`3` 重复、`4` NaN Value。 |
| **`fired_at`** | `int` | 默认模式下：检出异常时为首次触发告警的检查点前缀长度（1-based token 数；生僻字/乱码按规则实际依赖前缀计算，重复检测按 64-token 块边界、序列尾端或闭合工具调用边界计算），检测正常时为 `-1`。<br>兼容模式下恒为 `-1`。 |
| **`reason`** | `str` | 默认模式下：检出异常时为命中的规则描述，检测正常时为空字符串 `""`。<br>兼容模式下恒为空字符串 `""`。 |
