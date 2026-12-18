# Precision Data Collection in the vLLM Scenario

## Overview

msProbe can collect intermediate precision data during model execution in the vLLM inference scenario.

The supported modes and usage methods for different vLLM scenarios are as follows:

| Implementation | Hardware | PyTorch Eager Mode | PyTorch Graph Mode | Usage |
|------|------|:---:|:---:|---------|
| `vllm-ascend` | NPU | ✅ | ✅ | See vLLM-Ascend's official [msProbe Debugging Guide](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/msprobe_guide.html). |
| Native vLLM | GPU | ✅ | ❌ | Add the `PrecisionDebugger` API to `GPUModelRunner`. For details, see the following sections |

For details about performance changes in dump `statistics` mode and data volume collected in dump `tensor` mode, see [Dump Baseline](../../baseline/pytorch_data_dump_perf_baseline.md).

**Note**:

* For the native vLLM (GPU), data can be collected only in vLLM eager mode. When starting the service, you need to specify the `--enforce-eager` parameter. For vLLM-Ascend (NPU), both eager and graph modes are supported. For details, see its official document.
* In the vLLM-Ascend scenario, you are advised to directly reuse the capabilities that have been integrated in the official document and pass `dump_config_path` through `--additional-config`.
* `PrecisionDebugger` should be initialized as early as possible. It is recommended that the initialization be performed before the model execution logic in `GPUModelRunner.__init__` starts to ensure that related APIs can be encapsulated by the tool.
* Typically, `execute_model` takes a long time. You are advised to wrap the logic after `start` in a `try...finally` block, and call `stop` and `step` inside the `finally` clause. If wrapping the logic is inconvenient, you may also call `stop` and `step` before each `return` statement. Otherwise, result files such as `dump.json` may become incomplete.
* To collect `L0` or `mix` data, the `model` parameter needs to be passed to `start`. To collect only `L1` data, you can directly call `start()`.
* If a dynamo-related error occurs, set `export TORCHDYNAMO_DISABLE=1` on NPU to disable dynamo globally.
* The tool provides a fixed API support list. If you need to delete or add dump
  APIs, manually modify [support_wrap_ops.yaml](../../../../python/msprobe/pytorch/dump/api_dump/support_wrap_ops.yaml). The following is an example:

  ```yaml
  functional:  # functional indicates the operator type. Find the corresponding type and delete or add APIs in the following format:
    - conv1d
    - conv2d
    - conv3d
  ```

  Scenario where an API is deleted: The code logic of some models may involve native API type verification. When the tool performs the dump operation, the API type encapsulated by the model may be different from the native API type. In this case, the verification may fail. For details, see [Exceptions](../../support/faq.md#exception-handling) in *FAQs*.

## Preparations

**Environment Preparation**

Install msProbe by referring to [msProbe Installation Guide](../../install_guide/msprobe_install_guide.md).

**Constraints**

Only data of models implemented based on the PyTorch framework can be collected.

Currently, data collection and result analysis for low-precision scenarios (fp8/fp4) are not supported in graph mode. When collecting data with vLLM in graph mode, it is recommended to use conventional precision configurations such as fp16, bf16, or fp32.

## vllm-ascend Scenario

### Eager Mode

#### Quick Start

`vllm-ascend` has built-in support for msProbe. You can directly pass the dump configuration file path via `--additional-config` when starting the service. The following is an example provided in the official document:

```shell
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --dtype float16 \
  --enforce-eager \
  --host 0.0.0.0 \
  --port 8000 \
  --additional-config '{"dump_config_path": "/data/msprobe_config.json"}'
```

>[!NOTE]
>
>This method is applicable to `vllm-ascend` that has integrated msProbe capabilities. You do not need to manually modify the `GPUModelRunner` implementation.

#### Collecting Data for a Specified request_id

1. Modify the vllm-ascend code.

   Find the file to which the `NPUModelRunner` class of the vllm-ascend framework belongs: vllm_ascend/worker/model_runner_v1.py

   - Modify all call sites of `self._start_dump_data` in the `execute_model` method of the `NPUModelRunner` class.

       ```diff
       class NPUModelRunner(GPUModelRunner):
           ...
           def execute_model(
               self,
               scheduler_output: "SchedulerOutput",
               intermediate_tensors: IntermediateTensors | None = None,
           ) -> ModelRunnerOutput | IntermediateTensors | None:
               ...
       -       self._start_dump_data()
       +       self._start_dump_data(scheduled_tokens=scheduler_output.num_scheduled_tokens)
       ```

   - Modify the `_start_dump_data` method of the `NPUModelRunner` class.

       ```diff
       class NPUModelRunner(GPUModelRunner):
           ...
       -    def _start_dump_data(self) -> None:
       +    def _start_dump_data(self, **kwargs) -> None:
               if self.debugger is None or self._debugger_started:
                   return
       -       self.debugger.start(self.model)
       +       self.debugger.start(self.model, **kwargs)
               self._debugger_started = True
       ```

2. Configure request_id.

    vLLM adds the `chatcmpl-` prefix to the request_id. If a curl request specifies the request_id `<REQ_ID>`, `request_id` must be configured as `chatcmpl-<REQ_ID>` in config.json.

    Create a `config.json` file in the current directory to configure dump parameters. The following is an example:

    ```json
    {
       "task": "statistics",
       "dump_path": "/home/data_dump",
       "rank": [],
       "step": [],
       "level": "mix",
       "async_dump": false,
       "statistics": {
          "scope": [],
          "list": [],
          "data_mode": [
             "all"
          ],
          "summary_mode": "statistics",
          "request_id": "chatcmpl-req-0"
       }
    }
    ```

    For details about the `config.json` file and configuration examples, see [Configuration File Introduction](./config_json_introduct.md).

3. Start the vLLM service and begin data collection.

   When starting the service, enable eager mode and set `export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1` to disable random request_id. The following is an example:

   ```shell
   #!/bin/bash
   export TORCHDYNAMO_DISABLE=1
   export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
   vllm serve Qwen/Qwen2.5-0.5B-Instruct \
     --dtype float16 \
     --enforce-eager \
     --host 0.0.0.0 \
     --port 8000 \
     --additional-config '{"dump_config_path": "./config.json"}'
   ```

   After the service is started, send an inference request and specify request_id `req-0` through `-H "X-Request-ID: req-0"`. Dump is automatically triggered during request execution:

   ```shell
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -H "X-Request-ID: req-0" \
     -d '{
           "model": "Qwen/Qwen2.5-0.5B-Instruct",
           "messages": [{"role": "user", "content": "Explain gravity in one sentence."}],
           "max_tokens": 32,
           "temperature": 0
         }'
   ```

### ACLGraph Mode

#### Single-Point Collection

After completing full-network data collection and locating potentially abnormal operators via `PrecisionDebugger` in graph mode, you can use the `acl_save` interface to perform single-point saving of specific tensors for finer-grained layer-by-layer analysis.

**Usage**: In the model's forward code, simply call `acl_save(tensor, path)` on the tensor you wish to save.

Example:

```python
from msprobe.pytorch import acl_save

# In the model's forward method, call acl_save on the tensor you want to inspect
def forward(self, x):
    y = self.linear(x)
    acl_save(y, "./dump/linear_out.pt")  # Save intermediate tensor
    return y
```

`acl_save` generates `.pt` files in the specified path (with automatic sequence numbers appended to filenames, e.g., `linear_out_0.pt`, `linear_out_1.pt`), which can be loaded and analyzed directly using `torch.load()`.

In multi-rank scenarios, save paths should be distinguished by rank:

```python
acl_save(tensor, f'./dump/rank{torch.distributed.get_rank()}/tensor.pt')
```

For detailed information about the `acl_save` API, see [ACLGraph Data Collection](./aclgraph_dump_instruct.md#single-point-collection).

#### Full-Network Collection

For the full-network collection solution in graph mode, see [ACLGraph Data Collection](./aclgraph_dump_instruct.md#network-wide-collection).

## Community vLLM

The following uses a simple example to show how to use msProbe to collect precision data in `GPUModelRunner` of the native vLLM framework.

1. Create a configuration file.

    Create a `config.json` file in the current directory to configure dump parameters. The following is an example:

    ```json
      {
        "task": "statistics",
        "dump_path": "/home/data_dump",
        "rank": [],
        "step": [],
        "level": "mix",
        "async_dump": false,
        "statistics": {
          "scope": [],
          "list": [],
          "data_mode": [
            "all"
          ],
          "summary_mode": "statistics"
        }
      }
    ```

    For details about the `config.json` file and configuration examples, see [Configuration File Introduction](./config_json_introduct.md).

2. Enable msProbe in the vLLM framework.

    Find the file to which the `GPUModelRunner` class of the vLLM framework belongs, for example, `vllm/v1/worker/gpu_model_runner.py`.

    - Add `PrecisionDebugger` to the `__init__` method of `GPUModelRunner` and pass the `config.json` path.

      ```text
      class GPUModelRunner:
          def __init__(
              self,
              vllm_config: VllmConfig,
              device: torch.device,
          ):
              ################################ msprobe ################################
              from msprobe.pytorch import PrecisionDebugger, seed_all
              seed_all(mode=True)
              self.debugger = PrecisionDebugger(config_path="./config.json")
              ################################ msprobe ################################
              self.vllm_config = vllm_config
              self.device = device
              ...
      ```

    - Add `start`, `stop`, and `step` APIs to the `execute_model` method of `GPUModelRunner`.

      `execute_model` typically takes a long time. You are advised to use `try...finally` to handle the end logic in a unified manner. This approach requires minimal code modification and is less likely to miss a `return` branch.

      ```text
      @torch.inference_mode()
      def execute_model(
          self,
          scheduler_output: "SchedulerOutput",
          intermediate_tensors: Optional[IntermediateTensors] = None,
      ) -> Union[ModelRunnerOutput, torch.Tensor]:
          ################################ msprobe ################################
          if hasattr(self, "debugger"):
              self.debugger.start(model=self.model)
          ################################ msprobe ################################

          try:
              ...
              return output
          finally:
              ################################ msprobe ################################
              if hasattr(self, "debugger"):
                  self.debugger.stop()
                  self.debugger.step()
              ################################ msprobe ################################
      ```

      If using `try...finally` to wrap the entire code block is inconvenient, you can also add the following call before each corresponding `return` statement.

      ```text
      if hasattr(self, "debugger"):
          self.debugger.stop()
          self.debugger.step()
      return output
      ```

3. Start the vLLM service and collect data.

    When starting the service, you need to enable the eager mode. The following is an example:

    ```shell
    #!/bin/bash
    export TORCHDYNAMO_DISABLE=1

    vllm serve Qwen/Qwen2.5-0.5B-Instruct \
      --dtype float16 \
      --enforce-eager \
      --host 0.0.0.0 \
      --port 8000
    ```

    After the service is started, send an inference request. During the request execution, dump is automatically triggered.

    ```shell
    curl http://127.0.0.1:8000/v1/completions \
      -H "Content-Type: application/json" \
      -d '{
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "prompt": "Explain gravity in one sentence.",
            "max_tokens": 32,
            "temperature": 0
          }'
    ```

## Data Collection

vLLM uses the same precision data collection functions and data structure as PyTorch. For more details, see [Precision Data Collection in PyTorch](./pytorch_data_dump_instruct.md#data-collection).
