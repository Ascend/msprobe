# Response Anomaly

This document describes preparation, Default Mode (Token-Only Sequence), Compatible Mode (Legacy topk_logprobs), and API references for the msProbe Response Anomaly detection tool. It is intended for developers and testers who detect output collapse anomalies online or offline in inference services such as vLLM.

## 1. Introduction

Response Anomaly is an online/offline inference output anomaly detection tool provided by msProbe. Under non-intrusive, zero-reference-knowledge conditions, it detects output crash failures in enterprise-grade GenAI inference services in real time. The module supports two detection paths: **Default Mode (Token-Only Sequence)** and **Compatible Mode (Legacy topk_logprobs)**.

**Features**

- **Default Mode (Token-Only Sequence)**: Without collecting `topk_logprobs`, maintaining external configuration files, or running offline vocabulary generation scripts, it uses built-in rules and scoring weights with generated token ID sequences and the model tokenizer to detect rare-character/UTF-8 garbled text and repetition/circling reasoning out of the box, automatically detects reasoning end boundaries, and automatically skips closed paired `tool_call` spans across mainstream protocols.
- **Compatible Mode (Legacy topk_logprobs)**: When `topk_logprobs` are explicitly supplied, it runs the sliding-window token-and-logprob detection pipeline to identify rare characters, garbled text, repetition, and `NaN`/`Inf` anomalies.
- **Flexible integration**: Provides both the convenience function `analyze_output_anomaly` for single/batch calls and the reusable `ILLDetector` class for long-running services.

For initialization latency, single-request detection latency, and batch throughput reference data in Default Mode (Token-Only Sequence), see [Performance Baseline Report of the Response Anomaly Detection Tool](../baseline/response_anomaly_baseline.md).

## 2. Preparation Before Use

**Environment Preparation**

Install msProbe by referring to [*msProbe Installation Guide*](../install_guide/msprobe_install_guide.md).

**Default Mode (Token-Only Sequence) Preparation**

Prepare the tokenizer of the target model (a trusted local model directory path, a `tokenizer.json` file path, or an in-memory tokenizer instance loaded in the inference process) for vocabulary parsing; before passing a local model directory or tokenizer file, ensure that it comes from a trusted source. Repetition rules and rare-character scoring weights are built into the package, so no external threshold configuration or manual vocabulary mapping generation is required.

**Compatible Mode (Legacy topk_logprobs) Preparation**

Configure the following files only when using Compatible Mode (Legacy topk_logprobs) (defaults for DeepSeek-V3, GLM-4, and Qwen3 are bundled):

1. [config.yaml](../../../python/msprobe/response_anomaly/configs/config.yaml) configures the detection algorithm thresholds.

   ```yaml
   # Global configuration
   window_size: 128
   stride: 64

   # Rare characters
   rare_character:
     explogp_sum_thresh: 0.4  # Sum of topk logprob exponentials of a single token. When below the threshold, the token may be a rare character.
     category_thresh: 2  # Topk category statistics of a single token, used together with explogp_sum_thresh for combined judgment.
     top1_logp_thresh: -6 # When vocabulary information is unavailable, use the top1 logp for judgment.

   # Garbled text
   garbled:
     top1_logp_thresh: -5 # When the window_ratio condition is met but the category detection condition is not, if the logprob exceeds this threshold, it can also be considered garbled text.
     window_ratio: 0.2 # Ratio of characters meeting the condition to the sequence length.
     window_thresh: 0 # When the number of detected garbled windows exceeds this threshold, exit immediately and report garbled text. When 0, exit on the first detected window.

   # Repetition
   repetition:
     trajectory:   # Trajectory detection N-gram
       n: 3
       distinct_n_thresh: 0.2  # n-gram threshold
       logp_thresh: -0.2  # top1 logprob threshold

     acf:
       acf_threshold: 0.65  # Autocorrelation threshold
       logp_thresh: -0.2  # top1 logprob threshold

     single_window_thresh: 14  # When only one method detects a repetition, the number of detected repeated windows must exceed this threshold to trigger an exit. Adjust as needed.
     multi_window_thresh: 2 # When both the ACF and trajectory methods detect repetition simultaneously, the number of detected repeated windows must exceed this threshold to trigger an exit. Adjust as needed.
   ```

2. Configure the `mtype_config.json` file and the mapping file for `token_id` to character category.

   - `mtype_config.json` primarily stores the model name and the corresponding BOS and EOS token IDs, which are used to cross-validate the model invoked in subsequent detection.
   - The `token_id`-to-character-category mapping file primarily stores the categories corresponding to the model's token IDs, which are used for subsequent detection of rare characters and garbled text.

   > [!NOTE]
   >
   > msProbe provides the [mtype_config.json](../../../python/msprobe/response_anomaly/configs/mtype_config.json) file and token ID-to-character-category mapping files for the DeepSeek-V3, GLM-4, and Qwen3 models ([deepseekv3_128000.json](../../../python/msprobe/response_anomaly/token2category/deepseekv3_128000.json), [glm-4-7_151329.json](../../../python/msprobe/response_anomaly/token2category/glm-4-7_151329.json), [qwen3-30b-a3b_151643.json](../../../python/msprobe/response_anomaly/token2category/qwen3-30b-a3b_151643.json)). If you are using a different model, run the following commands to generate the corresponding files. Ensure that the local model directory comes from a trusted source; `gen_model_config.py` loads built-in tokenizers offline with `trust_remote_code=False` and never executes custom tokenization code from the model directory.

   ```bash
   # Enter the tool directory.
   cd /{msprobe_install_path}/msprobe/response_anomaly/tools
   # Execute the following script.
   python gen_model_config.py --model-path /home/Qwen3-30B-A3B --model-name Qwen3-30B-A3B
   ```

   | Parameter | Optional/Mandatory | Description |
   | :--- | :--- | :--- |
   | `--model-path` | Mandatory | Path to the model. |
   | `--model-name` | Mandatory | Model name, which determines the naming of the mapping file and the key in `mtype_config.json`. Enter the actual model name in the following format:<br>&#8226; Naming convention: Use `-_.` as the model name separator, e.g., `Qwen3-30B-A3B`, `glm-4.7-FP8`.<br>&#8226; msProbe converts the model name to lowercase and replaces the symbols `-_.` in the model name with `-`.<br>&#8226; Ensure consistency with the model name passed via the `model_configs` parameter of the [analyze_output_anomaly](#51-analyze_output_anomaly) API. |

   After the script executes successfully, the generated `mtype_config.json` directly replaces the original file content in the `response_anomaly/configs` directory, and the token ID-to-character category mapping file is generated in the `response_anomaly/token2category` directory.

## 3. Default Mode (Token-Only Sequence)

**Function Description**

Default Mode (Token-Only Sequence) uses only generated token ID sequences and the model tokenizer vocabulary with built-in rules and weights to detect the following output anomalies:

- **Rare characters / garbled text (`ill_type = 1`)**: Incremental UTF-8 corruption, rare-script characters scored by a built-in GBDT model, and abrupt cross-script anomalies.
- **Repetition / circling (`ill_type = 3`)**: Periodic token prefix loops, long single-character runs, rolling n-gram reuse, and MinHash sentence-level circling loops.
- **Multi-anomaly arbitration**: When both detectors trigger on the same sequence, the anomaly with the smaller `fired_at` prefix position is reported (`ill_type = 1` wins exact ties).
- **Automatic boundary and tool-call handling**: Automatically detects reasoning end markers from the tokenizer to separate reasoning from final answers, and automatically skips closed paired `tool_call` spans across mainstream protocols (Qwen/GLM/DeepSeek including DSML/Kimi-K2/Kimi-K3/Llama; unclosed tool-call spans remain subject to normal detection) while protecting explicit `<think>...</think>` blocks, retaining completed-sentence paraphrase history across skipped tool calls within the same inspected sequence to detect long-horizon reflective circling, and preserving original 1-based `fired_at` coordinates; as a fallback, 32 or more consecutive identical closed tool calls with no intervening output text are flagged as repetition anomalies (distinct-argument batch calls and fixed non-reflective transitions remain unflagged).

**Usage Example**

1. Convenience function `analyze_output_anomaly` (no `logprobs` required; accepts a 1D sequence or 2D batch; highlighted lines show the code added to the inference script):

   ```diff
    from vllm import LLM, SamplingParams
   +from msprobe.response_anomaly import analyze_output_anomaly

    # Define the input prompt.
    prompts = "Hello, my name is"

    # Set the sampling parameters (no logprobs needed).
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
    model_path = "/home/Qwen3-30B-A3B"

    # Initialize the model.
    llm = LLM(model=model_path)

    # Execute inference.
    outputs = llm.generate(prompts, sampling_params)

   +tokens = outputs[0].outputs[0].token_ids
   +# Returns [[is_ill, ill_type]] by default; pass return_detail=True for List[DetectionResult] with fired_at and reason.
   +result = analyze_output_anomaly([tokens], model_path)
   +print(f"is_ill:{result[0][0]},ill_type:{result[0][1]}")
   ```

2. In long-running inference services or across multi-request batches, instantiate and reuse `ILLDetector` at startup (accepts a trusted local model directory path, `tokenizer.json`, or `llm.get_tokenizer()`):

   ```python
   from msprobe.response_anomaly import ILLDetector

   detector = ILLDetector("/home/Qwen3-30B-A3B")

   # Single-sequence check -> DetectionResult
   res = detector.detect(outputs[0].outputs[0].token_ids)
   print(res.is_ill, res.ill_type, res.fired_at, res.reason)

   # Batch check -> [[is_ill, ill_type], ...] by default; pass return_detail=True for List[DetectionResult]
   results = detector.run([out.token_ids for out in outputs[0].outputs], return_detail=True)
   for item in results:
       print(item.is_ill, item.ill_type, item.fired_at, item.reason)
   ```

> [!NOTE]
>
> Ensure that any local model directory or tokenizer file path comes from a trusted source. When a directory does not contain `tokenizer.json` and falls back to `AutoTokenizer.from_pretrained`, it is loaded offline with `trust_remote_code=False` and never executes custom tokenization code; for models relying on custom tokenization code, pass an in-memory tokenizer instance already loaded in the inference process (e.g., `llm.get_tokenizer()`).

APIs used in the examples:

- [analyze_output_anomaly](#51-analyze_output_anomaly): Convenience entry point for single or batch inference output anomaly detection.
- [ILLDetector](#52-illdetector): Reusable detector class encapsulating vocabulary lookup and detection logic.

For more API details, see [5. API Introduction](#5-api-introduction).

**Output Description**

By default, `analyze_output_anomaly` and `detector.run` return `[[is_ill, ill_type], ...]`. Example 1 prints the following output when no anomaly is detected:

```text
is_ill:False,ill_type:0
```

When calling `detector.detect` or passing `return_detail=True`, [DetectionResult](#53-detectionresult) objects are returned. Example 2 prints output similar to the following when a periodic repetition loop is detected:

```text
True 3 192 vllm[32,2000]x3
```

Output fields in Default Mode (Token-Only Sequence):

- `is_ill`: `True` if an anomaly is detected; `False` if normal.
- `ill_type`: `0` indicates normal, `1` indicates rare characters or UTF-8 corruption, and `3` indicates repetition or circling reasoning.
- `fired_at`: First checkpoint prefix length (1-based token count) where an anomaly triggers; `-1` when normal.
- `reason`: Matched detection rule description; `""` when normal.

## 4. Compatible Mode (Legacy topk_logprobs)

**Function Description**

When `topk_logprobs` are explicitly supplied, the tool runs Compatible Mode (Legacy topk_logprobs), applying the sliding-window token-and-logprob detection pipeline to identify the following anomalies:

- **Rare characters (`ill_type = 1`)**: Occasional output of meaningless characters that do not fit the conversational context.
- **Garbled text (`ill_type = 2`)**: The model continuously outputs rare characters, producing obvious nonsense where normal conversation cannot proceed.
- **Repetition (`ill_type = 3`)**: Trajectory n-gram and autocorrelation (ACF) sliding-window detection of repeated content.
- **NaN Value (`ill_type = 4`)**: `nan`/`inf` values appear in `logprobs`.

> [!NOTE]
>
> In Compatible Mode (Legacy topk_logprobs), when `nan`/`inf` values appear in `logprobs`, NaN Value (`ill_type = 4`) is returned directly, indicating that model inference is already abnormal, and rare character, garbled text, and repetition detection will not be performed.

**Usage Example**

After completing the Compatible Mode (Legacy topk_logprobs) configuration in [2. Preparation Before Use](#2-preparation-before-use), collect and pass `topk_logprobs` in the inference script (highlighted lines show the code added to the script):

```diff
 from vllm import LLM, SamplingParams
+from msprobe.response_anomaly import analyze_output_anomaly

 # Define the input prompt.
 prompts = "Hello, my name is"

 # Set the sampling parameters.
 topk = 20  # Collect topk logprobs.
 sampling_params = SamplingParams(temperature=0.8, top_p=0.95, logprobs=topk, prompt_logprobs=1)

 # Initialize the model.
 llm = LLM(model="/home/Qwen3-30B-A3B")

 # Execute inference.
 outputs = llm.generate(prompts, sampling_params)

+topk_logprobs = [
+    {token_id: logprobs[token_id].logprob for token_id in logprobs}
+    for logprobs in outputs[0].outputs[0].logprobs
+]
+tokens = outputs[0].outputs[0].token_ids
+model_configs = "Qwen3-30B-A3B"
+# Call the API to perform response anomaly detection.
+result = analyze_output_anomaly([topk_logprobs], [tokens], [model_configs])
+# Print the anomaly detection results.
+print(f"is_ill:{result[0][0]},ill_type:{result[0][1]}")
```

**Output Description**

After execution, `analyze_output_anomaly` returns `[[is_ill, ill_type], ...]` by default. The preceding example prints the following output when no anomaly is detected:

```text
is_ill:False,ill_type:0
```

Output fields in Compatible Mode (Legacy topk_logprobs):

- `is_ill`: `True` if an anomaly is detected; `False` if normal.
- `ill_type`: `0` indicates normal, `1` indicates rare characters, `2` indicates garbled text, `3` indicates repetition, and `4` indicates NaN Value.
- When calling `detector(...)` or passing `return_detail=True` to `run(...)` via `ILLDetector` to obtain [DetectionResult](#53-detectionresult) objects, `fired_at` is fixed to `-1` and `reason` is fixed to `""` in Compatible Mode (Legacy topk_logprobs).

## 5. API Introduction

### 5.1 analyze_output_anomaly

**Function**

Detects anomalous responses during inference in real time. Runs Default Mode (Token-Only Sequence) when `topk_logprobs` is omitted; runs Compatible Mode (Legacy topk_logprobs) when `topk_logprobs` is explicitly supplied.

**Prototype**

```python
# 1) Default Mode (Token-Only Sequence) signature (no logprobs required)
analyze_output_anomaly(tokens, model_configs, *, return_detail=False)

# 2) Compatible Mode (Legacy topk_logprobs) signature
analyze_output_anomaly(topk_logprobs, tokens, model_configs)
```

**Parameters**

- **`tokens`** (`Sequence[int]` | `Sequence[Sequence[int]]` | `np.ndarray`): Required. A 1D token ID sequence or 2D batch of sequences.
- **`model_configs`** (`str` | `os.PathLike` | tokenizer object | `List[Any]`):
  - **Required in Default Mode (Token-Only Sequence)**: Path to a trusted local model directory, a `tokenizer.json` file, or an in-memory tokenizer instance (e.g., `llm.get_tokenizer()`; pass an in-memory tokenizer instance for models requiring custom tokenization code); a single target applies to the entire batch.
  - **Optional in Compatible Mode (Legacy topk_logprobs)**: Model name(s) consistent with `--model-name`, e.g., `['Qwen3-30B-A3B'] * 3`.
- **`topk_logprobs`** (`List[List[Dict[int, float]]]`, optional): Compatible Mode parameter containing per-request top-k logprobs. Only **omitting** this parameter runs Default Mode (Token-Only Sequence); passing it explicitly enters Compatible Mode (a per-request `None` or `[]` returns normal per legacy compatibility without falling back to Default Mode, and passing batch-level `None` raises `TypeError`).
- **`return_detail`** (`bool`, optional, default `False`): Returns `[[is_ill, ill_type], ...]` when `False`, or `List[DetectionResult]` when `True`.

> [!NOTE]
>
> In Compatible Mode (Legacy topk_logprobs), a single request must be wrapped in an outer `List`. In Default Mode (Token-Only Sequence), a 1D `tokens` sequence is automatically wrapped as a single-item batch.

**Returns**

Default return format: `[[is_ill, ill_type], ...]` (or `[DetectionResult(...), ...]` when `return_detail=True`).

Each request contains:

- **`is_ill`**: `bool`. Whether the output is anomalous (`True` indicates anomalous, `False` indicates normal).
- **`ill_type`**: `int`, anomaly type:
  - `0`: normal.
  - `1`: rare characters (in Default Mode, covers both rare characters and UTF-8 corruption).
  - `2`: garbled text (Compatible Mode).
  - `3`: repetition.
  - `4`: NaN Value (Compatible Mode).

**Example**

See the usage examples in [3. Default Mode (Token-Only Sequence)](#3-default-mode-token-only-sequence) and [4. Compatible Mode (Legacy topk_logprobs)](#4-compatible-mode-legacy-topk_logprobs).

### 5.2 ILLDetector

**Function**

Reusable detector holding tokenizer lookup tables and detection logic for high-throughput online or offline checks.

**Prototype**

```python
# 1) Default Mode (Token-Only Sequence) initialization
detector = ILLDetector(model_or_tokenizer)

# 2) Compatible Mode (Legacy topk_logprobs) config-path initialization
detector = ILLDetector(
    config_path="./configs/config.yaml",
    mtype_path="./configs/mtype_config.json",
    tk2cat_path="./token2category/",
)
```

**Parameters**

- **`model_or_tokenizer`**: Path to a trusted local model directory, path to a `tokenizer.json` file, or an in-memory tokenizer instance (pass an in-memory tokenizer instance for models requiring custom tokenization code) for Default Mode (Token-Only Sequence) initialization.
- **`config_path`** / **`mtype_path`** / **`tk2cat_path`**: Optional configuration file, model metadata file, and token-to-category directory paths for Compatible Mode (Legacy topk_logprobs) (when all three are omitted and the full default trio exists in the working directory, those working-directory files are used; otherwise any omitted path falls back to the bundled default).

**Returns**

`detector` is an instance of `ILLDetector` providing the following methods for single-sequence or batch detection:

- Default Mode (Token-Only Sequence):
  - `detect(tokens) -> DetectionResult`: Checks a single sequence.
  - `run(tokens, return_detail=False)`: Checks a batch of sequences.
- Compatible Mode (Legacy topk_logprobs):
  - `detector(topk_logprobs, tokens, model_config=None) -> DetectionResult`: Checks a single request.
  - `run(topk_logprobs, tokens, model_configs=None)`: Checks a batch of requests.

> [!TIP]
>
> Cold vocabulary parsing happens at startup; in long-running services, create and reuse `ILLDetector` instances (`detect` and `run` are stateless and safe to call repeatedly).

**Example**

See the usage examples in [3. Default Mode (Token-Only Sequence)](#3-default-mode-token-only-sequence).

### 5.3 DetectionResult

**Function**

Structured dataclass representing the anomaly detection result of a single output sequence.

**Definition**

```python
@dataclass
class DetectionResult:
    is_ill: bool = False
    ill_type: int = 0
    fired_at: int = -1
    reason: str = ""
```

**Attributes**

| Field | Type | Description |
| :--- | :--- | :--- |
| **`is_ill`** | `bool` | Whether an anomaly was detected (`True` for anomalous, `False` for normal). |
| **`ill_type`** | `int` | Anomaly type code (`0` normal, `1` rare characters or Default Mode UTF-8 corruption, `2` Compatible Mode garbled text, `3` repetition, `4` Compatible Mode NaN Value). |
| **`fired_at`** | `int` | First checkpoint prefix length (1-based token count) where an anomaly triggers in Default Mode (rule-dependency prefix for rare-character checks; 64-token block boundaries, sequence tail, or closed tool-call boundary for repetition checks); `-1` when normal or in Compatible Mode. |
| **`reason`** | `str` | Matched rule description in Default Mode; `""` when normal or in Compatible Mode. |
