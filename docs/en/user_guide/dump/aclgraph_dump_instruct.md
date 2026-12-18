# aclgraph_dump User Guide

## Introduction

When performing precision alignment in **PyTorch ACLGraph** mode, the overall strategy is as follows: **first network-wide screening, then single-point deep dive**. Use **network-wide collection** to quickly narrow down the anomaly scope, and then perform **single-point collection** on suspected problematic operators and save their tensor data for fine-grained investigation. `aclgraph_dump` provides the following collection capabilities:

- Single-point collection: `acl_save`
- Network-wide collection: `AclGraphDumper`, which supports statistical value collection, real tensor data collection, custom API collection, and dynamic enable/disable.

## Preparation

**Environment Preparation**

1. Install and correctly configure TorchNPU.
2. Install the msProbe tool. For details, see *[msProbe Installation Guide](../../install_guide/msprobe_install_guide.md)*.

>[!NOTE]
>
>When building from source, the `aclgraph_dump` module must be included. Install it using the following command:
>
>`python3 build.py -e include-mod=aclgraph_dump -e no-check=true`

**Constraints**

- Only the PyTorch framework is supported.
- Building `aclgraph_dump` requires TorchNPU to participate in compilation; if this module is not included, the feature will not function properly.

## Network-wide Collection

### Quick Start

1. Before using the network-wide collection feature, you need to configure the file (`config.json`):

    ```json
    {
    "task": "statistics",
    "dump_path": "./L0_dump",
    "rank": [],
    "level": "L0",
    "statistics": {
        "list": ["linear", "attention"],
        "slice": [{"end": 1024}]
    }
    }
    ```

    **Reference**

    The currently supported configuration items for network-wide `aclgraph dump` are as follows:

    | Configuration Item | Optional/Mandatory | Description |
    | --- | --- | --- |
    | `task` | Optional | Collection task type (`str`). Values:<br/>&#8226; `statistics`: collects statistics; see the example in this section.<br/>&#8226; `tensor`: collects tensor data; see [Tensor Network-wide Collection](#tensor-network-wide-collection).<br/>&#8226; `nan_check`: detects NaN and saves all inputs and outputs of a call if any output contains NaN; see [Automatic NaN Detection](#automatic-nan-detection).<br/>Defaults to `statistics`. |
    | `dump_path` | Mandatory | Dump result output directory, string. The tool checks and creates this directory. |
    | `rank` | Optional | Specifies the rank(s) to collect, list[int \| str]. The default value is empty, meaning all ranks are collected. Strings only support the `start-end` range format. Full-network collection is not enabled for non-target ranks. |
    | `dump_enable` | Optional | Collection switch, bool. The default value is `true`. Modifying this field at runtime dynamically enables or disables collection. For details, see [Dynamic Enable/Disable](#dynamic-enabledisable). |
    | `level` | Optional | Collection level, string. Supports `L0`, `L1`, and `mix`. The default value is `L0`.<br>`L0` collects module input/output; `L1` collects API input/output; and `mix` collects both module and API. |
    | `list` | Optional | Keyword filter list for module or API names, list[str]. The default value is empty, meaning all data covered by the current `level` is collected. |
    | `custom_api` | Optional | Python functions, classes, methods, modules, or packages, as a `list[str]`. Applies to `statistics`, `tensor`, and `nan_check`. See [Custom API Collection](#custom-api-collection). |
    | `slice` | Optional | Slices a tensor, list[dict]. Takes effect only for the `statistics` task. For details, see [slice Configuration](./config_json_introduct.md#slice-configuration). |

2. After completing the file configuration (`config.json`), the following example shows how to use the network-wide collection function:

    ```diff
      import torch
      import torch_npu
    + from msprobe.pytorch import AclGraphDumper

      N,D_in, H, D_out = 640, 4096, 2048, 1024
      # Initialize the model.
      model = torch.nn.Sequential(
        torch.nn.Linear(D_in, H),
        torch.nn.ReLU(),
        torch.nn.Linear(H, D_out)
      ).npu()
    + # Set the default device to ensure the collection switch is created on the NPU before graph compilation.
    + torch.set_default_device("npu:0")
    + # Initialize the configuration.
    + dumper = AclGraphDumper('./config.json')
    + # Configure the collection task before graph compilation.
    + dumper.start(model)
      static_input = torch.randn(N, D_in).npu()
      static_target = torch.randn(N, D_out).npu()

      g = torch.npu.NPUGraph()
      # Graph compilation
      with torch.npu.graph(g):
        static_target = model(static_input)

      real_inputs = [torch.rand_like(static_input) for _ in range(10)]
      real_targets = [torch.rand_like(static_target) for _ in range(10)]

      for data, target in zip(real_inputs, real_targets):
        static_input.copy_(data)
        static_target.copy_(target)
        # Graph replay.
        g.replay()
    +   # Dump data.
    +   dumper.step()
    ```

### Network-wide Collection Overview

#### Overview

`AclGraphDumper` is used for network-wide collection of intermediate data. It supports collection at the module level, API level, and module + API level. The `statistics` task outputs tensor shapes, data types, and statistical values; the `tensor` task outputs real tensor data.
The initialization and `start` call of `AclGraphDumper` must be completed before model graph compilation (such as `torch.npu.graph` or `torch.compile`).

When a module or API returns no tensors, for example when it returns a communication handle or `None`, the `statistics`, `tensor`, and `nan_check` tasks record the input tensors as outputs using their values after the call. The tasks traverse positional arguments first, then keyword arguments, and number the outputs consecutively starting at 0. Collection is scheduled when the API returns, which can precede the completion of asynchronous communication.

> [!NOTE]
>
> Using network-wide collection makes the graph capture phase slower. This is because the tool inserts collection nodes into the ACLGraph during capture (for statistics computation or tensor data preparation). As the collection scope grows, more nodes are added to the graph, and the capture phase takes longer accordingly; the more modules/APIs are collected, the more noticeable the impact. After capture, these collection nodes become part of the graph and execute on every replay to collect data.

#### Interfaces

**Prototype**

```python
AclGraphDumper(config_path: str | None = None)
```

**Parameter Description**

| Name | Optional/Mandatory | Description |
| --- | --- | --- |
| `config_path` | Optional | Configuration file path, string. If not passed, the built-in `config.json` in the msProbe package is read by default. The collection task and its parameters are all read from this file. |

**Prototype**

```python
AclGraphDumper.start(model: torch.nn.Module) -> None
```

**Parameter Description**

| Name | Optional/Mandatory | Description |
| --- | --- | --- |
| `model` | Mandatory | Model to be collected, of type `torch.nn.Module`. |

**Prototype**

```python
AclGraphDumper.step(dump: bool = True) -> None
```

**Parameter Description**

| Name | Type | Description | Mandatory |
| --- | --- | --- | --- |
| `dump` | bool | Whether to write the current statistical results to `dump.json`; takes effect for the `statistics` and `nan_check` tasks. `True`: clear statistics and write to disk, and `step_id` increments by 1; `False`: only clear statistics without writing to disk, and `step_id` does not increment (can be used during the `dummy_run` warm-up phase). For the `tensor` task, the `.pt` files generated in the current step are archived and `step_id` advances. | No |

If collection has not been started, it returns directly.

### Automatic NaN Detection

In graph mode, use `AclGraphDumper`. Only `check_mode: "isnan"` is supported, and the detection scope is NaN in tensors. Call `start(model)` before graph compilation, and call `step()` after each replay to save the results.

Complete configuration example:

```json
{
  "task": "nan_check",
  "dump_path": "./nan_dump",
  "rank": [],
  "dump_enable": true,
  "level": "L1",
  "nan_check": {
    "check_mode": "isnan",
    "list": [],
    "detail": true
  }
}
```

**Parameters**

| Parameter | Required/Optional | Description |
| ---- | --------- | ---- |
| `task` | Mandatory | Set to `"nan_check"`. |
| `dump_path` | Mandatory | Result directory, of type `str`. |
| `rank` | Optional | The rank(s) to collect, of type `list[int \| str]`. Defaults to `[]`, meaning all ranks. Strings support the `"start-end"` range format. Before the distributed environment is initialized, data of the current process is collected. |
| `dump_enable` | Optional | Of type `bool`, defaults to `true`. Controls result saving and supports [Dynamic Enable/Disable](#dynamic-enabledisable). |
| `level` | Optional | Of type `str`, defaults to `"L0"`. `L0` checks modules, `L1` checks APIs, and `mix` checks both. |
| `check_mode` | Optional | Of type `str`, defaults to `"isnan"`. Graph mode supports only this value. |
| `list` | Optional | Module/API name keywords, of type `list[str]`. Defaults to `[]`, meaning all data covered by the current `level` is collected. |
| `custom_api` | Optional | Explicitly specifies Python functions, classes, methods, modules, or packages. See [Custom API Collection](#custom-api-collection). |
| `detail` | Optional | Of type `bool`, defaults to `true`. Controls whether `dump.json` is generated. See [nan_check Task Output](#nan_check-task). |

If any output of a call contains NaN, all inputs and outputs of that call are saved. When a call returns no tensors, the input tensors used as outputs also participate in NaN detection. Outputs are collected after the call. Inputs to modules and standard operators are also collected after the call. For custom APIs, inputs are collected from a snapshot taken before the call. APIs whose names contain `empty` are skipped.

For the meaning of `is_nan` on tensors and the description of special data types, see [Usage Example: is_nan Field](./pytorch_nan_check_quickstart.md#is_nan-field). In graph mode, FakeTensors and meta tensors are filtered out during collection. For the on-disk format, see [nan_check Task Output](#nan_check-task).

### Tensor Network-wide Collection

With `task` set to `tensor`, `AclGraphDumper` collects tensors from positional and keyword arguments before each selected module or API call and collects output tensors after the call. An example configuration is as follows:

```json
{
    "task": "tensor",
    "dump_path": "./tensor_dump",
    "rank": [],
    "dump_enable": true,
    "level": "mix",
    "tensor": {
        "list": ["linear", "attention"]
    }
}
```

After each ACLGraph replay, call `dumper.step()`, and the tool archives the `.pt` files generated by this replay into the corresponding `step` directory. The input, keyword arguments, and output of the same API call share a call index, and the file name format is as follows:

```text
{api_name}.{call_index}.{input|input_kwargs|output}.{index}.pt
```

For a single Tensor output, use `output.0.pt`; for tuple/list outputs, use `output.0.pt`, `output.1.pt`, etc., by position. For nested containers, continue appending positions or dictionary keys.

In the preceding format, `{api_name}` identifies the collection target, such as the module name `linear`, a Python function's full import path, or a PyTorch operator name. See [Custom API Collection](#custom-api-collection).

The process identifier in the directory is distinguished by running scenario: in the multi-rank scenario, `rank{rank_id}` is used; in the single-rank scenario, `rank0` is used; if the distributed environment is not initialized in the single-rank scenario, `pid{pid}` is used.

During collection, the `dump_tensor_data` directory is divided into the following two types (`{process_dir}` below represents the above process identifier):

- `dump_path/dump_tensor_data/{process_dir}`: A temporary working directory used to store the `.pt` files generated by the current replay that have not yet been archived. After `dumper.step()` is called, the files in it are moved to the corresponding `step` directory. The temporary working directory is retained for subsequent replays, so it is usually empty after `step()` is executed. Do not delete or rename this directory during collection.
- `dump_path/step{step_id}/{process_dir}/dump_tensor_data`: The archive directory of the current step, used to store the tensor data finally written to disk in this replay. When viewing or parsing the collection results, use the `.pt` files in this directory.

> [!NOTE]
>
> Tensor network-wide collection incurs significant disk and transfer overhead. It is recommended to narrow the collection scope in combination with `level` and `list`.

### Custom API Collection

`statistics.custom_api`, `tensor.custom_api`, and `nan_check.custom_api` accept a list of strings. A single list can include Python functions, classes, methods, modules, and packages. These targets are collected in addition to those selected by `level` and `list`. The `statistics` task writes input and output statistics for these APIs to `dump.json`.

```json
{
    "task": "tensor",
    "dump_path": "./tensor_dump",
    "level": "L1",
    "tensor": {
        "custom_api": [
            "my_package.ops.reshape_and_cache"
        ]
    }
}
```

When you specify a Python package, `start()` recursively discovers its submodules and wraps package-owned functions, explicitly exported functions, and public methods of the package's public classes, including inherited methods. This includes submodules exposed by pybind extensions. The dumper logs submodules it cannot import. For example, `"custom_api": ["deep_ep"]` collects the package's Buffer methods such as `dispatch()` and `combine()`. The following example uses the `deep_gemm` package.

```json
{
    "task": "nan_check",
    "dump_path": "./nan_dump",
    "nan_check": {
        "custom_api": ["deep_gemm"]
    }
}
```

Call `AclGraphDumper.start()` before graph compilation or capture so the selected functions run through their wrappers during capture.

If your code imports functions or caches bound methods before `start()`, call `register_custom_api()` before those references are bound. This method installs wrappers from the configuration. Call `start(model)` on the same instance to enable collection. For early registration of a function whose caller has yet to import it, use its full path, such as `tile_ops.norm.norm`.

```python
from msprobe.pytorch import AclGraphDumper

dumper = AclGraphDumper("config.json")
dumper.register_custom_api()
# Load the model and its dependencies here.
dumper.start(model)
```

For a module-level statement such as `from tile_ops.norm import norm as tile_norm`, use `"custom_api": ["tile_norm"]` or `"custom_api": ["tile_ops.norm.norm"]`. At startup the dumper wraps the function and aliases in loaded modules that refer to the same function. If a short name matches different functions, the error lists the candidate full paths.

Use a class's full path to collect its public methods, including inherited methods. To collect specific methods, use their full paths, such as `"custom_api": ["my_package.Buffer.dispatch", "my_package.Buffer.combine"]`. Wrappers are installed on the class, so they also apply when existing instances look up the method. Collection runs when the method returns. If an asynchronous API returns tensors from a later method, select the method that returns the tensors.

`tensor` and `nan_check` skip single-pass iterators such as generators so callers can consume them.

When the return value of a custom API contains tensors, `nan_check` checks the returned tensors and tensor arguments named `out` in the function signature as outputs. If any output contains NaN, the positional arguments, keyword arguments, and outputs of that call are saved, and the three kinds of data share the same replay call index.

File names for Python APIs start with the function's full import path. For example, configuring `my_package.ops.reshape_and_cache` produces file names like these:

```text
my_package.ops.reshape_and_cache.0.input.0.pt
my_package.ops.reshape_and_cache.0.input_kwargs.value_cache.pt
my_package.ops.reshape_and_cache.0.output.0.pt
```

The full import path prefix distinguishes same-named methods under different modules or classes, preventing the data of same-named methods from being mixed into the same group of file names and misaligned when data is fetched by file name. The call index is counted independently by full import path.

### Dynamic Enable/Disable

Setting `dump_enable` at the root level of the configuration file controls whether the `statistics`, `tensor`, and `nan_check` tasks save collection results:

```json
{
    "task": "tensor",
    "dump_path": "./tensor_dump",
    "dump_enable": false,
    "level": "L1",
    "tensor": {
        "list": []
    }
}
```

Even if the initial value is `false`, `AclGraphDumper.start()` must be called before graph compilation so that the collection nodes are added to the ACLGraph. You can directly modify `dump_enable` in the same configuration file at runtime without recompiling the graph:

- `dumper.step()` detects configuration file changes and refreshes the switch.
- The new switch value takes effect from the subsequent ACLGraph replay.
- Dynamic refresh updates only `dump_enable`; modifying `task`, `level`, `list`, `custom_api`, or `slice` at runtime does not change the captured graph.

`nan_check` also refreshes the switch in `dumper.step()`, and modifications take effect from subsequent replays. `dump_enable: true` enables tensor and detection JSON saving. In-graph NaN detection runs on every replay.

The `statistics` and `tensor` tasks share the Host dynamic switch. Adjacent collection points with no interspersed model tasks are merged into one Host callback; during replay, each group reads the switch once, and if it is disabled, returns directly without copying tensors, computing statistical values, or saving data.

The `tensor` task retains the Python `contiguous()`, and the capture process manages the device memory required for contiguity; when collection is disabled, the existing contiguity operations in the graph still execute. The `statistics` task retains the original shape/stride, and only when collection is enabled does it copy the storage range and compute statistics on the CPU.

Collection callbacks are submitted in order through the TaskQueue. When the switch changes, the tool first waits for the callbacks on the current stream to complete, and then updates the Host switch; subsequent replays use the new state. When collection remains disabled, `statistics` adds no collection-specific synchronization, while `tensor` retains the original step synchronization and file archiving checks.

Rebuilding and reinstalling the `aclgraph_dump` C++ extension is required. The capture task query and destroy callback interfaces have been verified on CANN 9.1.0 and torch_npu 2.10.0.post4; older CANN versions and multi-stream concurrent switching have not yet been verified.

> [!NOTE]
>
> For the `statistics` task, calling `dumper.step()` with `dump_enable=false` does not create a dump directory or `dump.json`, but the step number still increments. When collection is re-enabled afterward, the results are written to the corresponding step directory. `dumper.step(dump=False)` also does not write to disk and does not increment the step number.

### Output Description

#### statistics Task

**Single-Rank Scenario**

The output path of `AclGraphDumper` is usually: `dump_path/step{step_id}/rank0/dump.json`. If the distributed environment is not initialized, the output path is: `dump_path/step{step_id}/pid{pid}/dump.json`.

Example of the generated directory:

```text
L0_dump
├── step0
│   └── rank0
│       └── dump.json
├── step1
│   └── rank0
│       └── dump.json
├── step2
|   └── rank0
|       └── dump.json
```

**Multi-Rank Scenario**

The output path of `AclGraphDumper` is `dump_path/step{step_id}/rank{rank_id}/dump.json`.

Example of the generated directory:

```text
L0_dump
├── step0
│   └── rank0
│   |    └── dump.json
│   └── rank1
│   |    └── dump.json
│   └── rank2
│         └── dump.json
```

#### tensor Task

The output path in the single-rank scenario is: `dump_path/step{step_id}/rank0/dump_tensor_data/*.pt`; if the distributed environment is not initialized, the output path is: `dump_path/step{step_id}/pid{pid}/dump_tensor_data/*.pt`. The output path in the multi-rank scenario is: `dump_path/step{step_id}/rank{rank_id}/dump_tensor_data/*.pt`.

```text
tensor_dump
├── dump_tensor_data
│   └── rank0                         # Temporary working directory of the current replay
├── step0
│   └── rank0
│       └── dump_tensor_data          # Archived data of step0
│           ├── linear.0.input.0.pt
│           └── linear.0.output.0.pt
└── step1
    └── rank0
        └── dump_tensor_data          # Archived data of step1
            ├── linear.1.input.0.pt
            └── linear.1.output.0.pt
```

`.pt` files can be read using `torch.load`.

The `tensor` task does not generate `dump.json`.

#### nan_check Task

Results are stored under `dump_path/step{step_id}/{process_dir}/`. After the distributed environment is initialized, `{process_dir}` is `rank{rank_id}` (`rank0` in the single-rank scenario); before initialization, it is `pid{pid}`.

The following example corresponds to `detail: true`; with `detail: false`, only the `.pt` files of calls whose outputs contain NaN are kept. In graph mode, the output file types are `dump.json` and `.pt`.

- `detail: true` (default): `dump.json` records each input and output tensor's `dtype`, `shape`, and `is_nan`. A value of `1` means the tensor contains NaN, `0` means the NaN check is passed, and `null` means the detection result is unknown.
- Positional inputs are under `input_args`, keyword inputs under `input_kwargs`, and outputs under `output`.
- If any output tensor contains NaN, all inputs and outputs are saved under `dump_tensor_data/`, and JSON records link to the files through `data_name`. Calls without a NaN output do not have `data_name` fields.
- `detail: false`: The output files contain only the `.pt` files of the aforementioned calls whose outputs contain NaN.

In the following `detail: true` example, both `input_args[1].is_nan` and `output[0].is_nan` of `Aten.add` are `1`, which means the second positional-argument tensor and the first output tensor contain NaN. Therefore, both input tensors and the output tensor of this call are saved. File names use the `{api_name}.{call_index}.{input|input_kwargs|output}.{index}.pt` format, and the corresponding files are read through the `data_name` fields below:

```text
nan_dump
└── step0
    └── rank0
        ├── dump.json
        └── dump_tensor_data
            ├── Aten.add.0.input.0.pt
            ├── Aten.add.0.input.1.pt
            └── Aten.add.0.output.0.pt
```

Example content of `dump.json` (`dump_data_dir` is the actual save path):

```json
{
  "task": "nan_check",
  "level": "L1",
  "framework": "pytorch",
  "dump_data_dir": "/path/to/nan_dump/step0/rank0/dump_tensor_data",
  "data": {
    "Aten.add.0.forward": {
      "input_args": [
        {
          "type": "torch.Tensor",
          "dtype": "torch.float32",
          "shape": [2],
          "is_nan": 0,
          "data_name": "Aten.add.0.input.0.pt"
        },
        {
          "type": "torch.Tensor",
          "dtype": "torch.float32",
          "shape": [2],
          "is_nan": 1,
          "data_name": "Aten.add.0.input.1.pt"
        }
      ],
      "output": [
        {
          "type": "torch.Tensor",
          "dtype": "torch.float32",
          "shape": [2],
          "is_nan": 1,
          "data_name": "Aten.add.0.output.0.pt"
        }
      ]
    }
  }
}
```

### Comparison Description

The `statistics` task can directly use `msprobe compare` to compare the network-wide collection results.
After the comparison is complete, a CSV report file is generated, for example: `compare_result_{rank_id}_{timestamp}.csv`.

In a distributed multi-process scenario, compare result files are usually generated by rank. Please view the results in conjunction with the rank dimension.

## Single-Point Collection

### Quick Start

The following example shows how to save a tensor during the forward pass:

```diff
  import torch
  import torch_npu

+ from msprobe.pytorch import acl_save


  class ToyModel(torch.nn.Module):
      def __init__(self):
          super().__init__()
          self.linear = torch.nn.Linear(8, 4)

      def forward(self, x):
          y = self.linear(x)
+         # Save the intermediate tensor
+         acl_save(y, "./dump/linear_out.pt")
          return y


  if __name__ == "__main__":
      model = ToyModel().to("npu:0")
      x = torch.randn(2, 8, device="npu:0")
      out = model(x)
```

### Single-Point Collection Overview

#### Overview

`acl_save` is used to save tensor data. After being called, it generates a `.pt` file.

#### Interfaces

**Prototype**

```python
acl_save(x: torch.Tensor, path: str) -> torch.Tensor
```

**Parameter Description**

| Name | Optional/Mandatory | Description |
| --- | --- | --- |
| `x` | Mandatory | The tensor to be saved, of type `torch.Tensor`. |
| `path` | Mandatory | The save path (relative or absolute paths are supported), of type string. The actual file name written to disk will append a sequence number to the file name in this path, in the format `{base}_{seq}.pt`. For example, if `./dump/act.pt` is passed, the actual files written to disk are `./dump/act_0.pt` and `./dump/act_1.pt`. |

**Return Value**

Return a tensor with the same shape as the input, used only to trigger the save operation.

#### Usage Example

1. Single-point saving during inference

    ```python
    from msprobe.pytorch import acl_save

    logits = model(x)
    acl_save(logits, "./dump/logits.pt")
    ```

2. Single-point collection in multi-rank scenarios

   ```python
   # In multi-rank scenarios, differentiate ranks as shown below.
   # Ensure that the "./dump/rank{torch.distributed.get_rank()}" directory has been created. Otherwise, a directory-not-found error will occur.
   acl_save(tensor, f'./dump/rank{torch.distributed.get_rank()}/tensor.pt')
   ```

### Output Description

After calling `acl_save`, `.pt` files are generated in the directory specified by path (the file names are automatically appended with sequence numbers), for example: `./dump/act_0.pt`, `./dump/act_1.pt`, `./dump/act_2.pt`.

### Data Parsing

The `.pt` file is in PyTorch serialization format and can be read using `torch.load`:

```python
import torch

tensor = torch.load("./dump/act_0.pt")
```

## Appendix

### FAQs

**1. Import error: Failed to import msprobe.lib.aclgraph_dump_ext**

Please verify:

- The compilation and installation are completed using `python3 build.py -e include-mod=aclgraph_dump -e no-check=true`;
- TorchNPU is installed and the environment variables are correctly configured.
- The current system is Linux.

**2. `Allocate SQ failed`**

On CANN versions earlier than 8.5.0 (excluding 8.5.0), `Allocate SQ failed` may occur due to SQ not being reused in older versions. You can work around this by changing `CurrentNPUStream` to `DefaultNPUStream` in `ccsrc/aclgraph_dump/aclgraph_dump.cpp`, or upgrade to CANN 8.5.0 or later.

**3. Runtime message: `[WARNING]: Invalid statistics detected. Please use tensor mode to collect the affected data.`**

When the statistical results contain statistics with a null value (that is, some statistics cannot be computed, such as min, max, mean, and norm recorded as null), the system triggers this message. The cause of uncomputable statistics is not limited to low-precision data types; some pre-allocated tensors (such as tensors created via torch.empty) can also cause this problem. If you need to further analyze the affected data, it is recommended to switch to real tensor data mode for collection. For details, see [Tensor Network-wide Collection](#tensor-network-wide-collection).
