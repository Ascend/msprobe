# vLLM KV Cache Recording and Validation

## Introduction

KV Cache stores the Key/Value data for tokens during model generation. vLLM manages this data in cache blocks, each containing storage slots for multiple tokens. The Scheduler assigns cache blocks to each request. Model execution uses `block_table` to specify the blocks to read and `slot_mapping` to specify each token's write slot.

KV Trace records request identifiers, cache block IDs, token positions, and read/write locations. It checks whether the locations specified in model inputs agree with the blocks assigned by the Scheduler. For example, when a token should use slot 80 and the model input specifies slot 96, the log identifies the request, rank, token index, and differing slots to help locate the issue.

## Preparations

**Install msProbe**

Run the following commands in the Python environment where vLLM is deployed to install msProbe from source:

```shell
git clone https://gitcode.com/Ascend/msprobe.git
cd msprobe
pip install --no-deps .
```

**Constraints**

- The feature supports vLLM Ascend v0.34.0 and later in eager and graph modes.
- Use Model Runner V2 (MRV2) for inference. Set `VLLM_USE_V2_MODEL_RUNNER=1` before starting the service.

## Function

**Function Description**

Record each scheduling step's requests, cache blocks, read/write locations, and results. Check the consistency of request identifiers, token counts, cache block IDs, and write slots. Inspect the service logs to locate failures by request, rank, and KV Cache group.

**Command Format**

```shell
vllm serve <model_path> --enforce-eager --additional-config '<additional_config>'
```

**Parameter Description**

| Parameter Name | Optional/Mandatory | Parameter Description |
| --- | --- | --- |
| `<model_path>` | Mandatory | Model path |
| `--additional-config` | Mandatory | JSON configuration containing the `kv_trace` object. Example: `--additional-config '{"kv_trace":{"enabled":true,"action":"log","slot":true}}'`. See [kv_trace Object Parameters](#kv_trace_parameters) for the fields |

**kv_trace Object Parameters**<a name="kv_trace_parameters"></a>

| Parameter Name | Optional/Mandatory | Parameter Description |
| --- | --- | --- |
| `enabled` | Optional | Boolean: `true` enables KV Trace and `false` disables it. The service starts with KV Trace disabled; supplying a `kv_trace` configuration gives this field a default value of `true` |
| `action` | Optional | `log` (default): record check failures and continue inference; `raise`: record check failures and raise `KVGuardError`, ending the inference engine |
| `slot` | Optional | Boolean, default `false`. Set `true` together with `enabled=true` to check slot addresses. See [Slot Parameter](#slot_parameter) for supported scenarios |

**Slot Parameter**<a name="slot_parameter"></a>

With `slot` enabled, KV Trace compares the cache slot assigned to each token by the scheduler with the write location specified in the model input. Slot checks apply to standard decoding with decoder-only models. Use `slot=false` to keep basic KV Trace records when the effective service configuration enables Dual Batch Overlap (DBO) or speculative decoding.

| Scenario | Configuration and checks |
| --- | --- |
| Local KV Cache | Supports prefill context parallelism (PCP) and decode context parallelism (DCP). PCP checks each process's token indices and write masks against the global slots. DCP checks write slots against the current rank's cache shard |
| Disaggregated prefill and decode (PD) | Use one full-attention cache group and set TP, PP, PCP, and DCP to 1. Configure `MooncakeConnectorV1` as `kv_producer` on prefill and `kv_consumer` on decode. Prefill checks exported blocks against request bindings. After the read returns, decode checks source addresses, destination addresses, and coverage across the transfer |
| Preemption offload and restore | Use the `kv_consumer` role of `PreemptOffloadConnector`, one full-attention cache group, and TP, PP, PCP, and DCP set to 1. Checks cover the source and destination blocks, cache capacity, and completion event for each transfer batch. See [Preemption offload and restore configuration](#kv_trace_preempt_offload_config) |

**Usage Example**

The following example enables KV Trace and slot checks in Eager mode and saves the service log to `server.log`:

```shell
export VLLM_USE_V2_MODEL_RUNNER=1
vllm serve /path/to/model \
  --enforce-eager \
  --additional-config '{"kv_trace":{"enabled":true,"action":"log","slot":true}}' \
  > server.log 2>&1
```

Enable `slot=true` when investigating shifted token write locations, tail-block bounds, or write-slot conflicts between requests.

Replace `/path/to/model` with the model path. For graph mode, remove `--enforce-eager` from the command above and use the service's existing compilation configuration.

Use `log` to collect context during investigation. Use `raise` to stop inference after a check fails. Enable tensor, statistics, and NaN dumping through their respective configurations.

**Preemption offload and restore configuration**<a name="kv_trace_preempt_offload_config"></a>

To validate preemption offload and restore on their own, use these arguments with the command above on the Decode node of a disaggregated prefill and decode deployment. Set `--kv-transfer-config` and merge `scheduler_config` and `kv_trace` from the example into your existing `--additional-config`.

```shell
--kv-transfer-config '{
  "kv_connector": "PreemptOffloadConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use_per_rank": 268435456,
    "enable_offload_prefix_caching": false
  }
}' \
--additional-config '{
  "scheduler_config": {"recompute_scheduler_enable": true},
  "kv_trace": {"enabled": true, "action": "log", "slot": true}
}'
```

**Output Description**

KV Trace writes to process stdout. The command above saves the service log to `server.log`, where you can search for `[KV_GUARD]`. For log formats and field meanings, see [Log Output Description](#log-output-description).

## Log Output Description

### Log Format and Example<a name="kv_trace_log_example"></a>

Each record contains a log prefix, `[KV_GUARD]`, an event name, and JSON fields. Regular records use INFO; `kv.violation` and `kv.error` use ERROR.

This single-card Eager example shows selected fields with slot checks enabled. Log prefixes such as timestamps and process IDs are omitted. Request `req-1` processes two tokens in this step using cache block 5:

```text
[KV_GUARD] kv.enabled {"rank":0,"action":"log","boundary":"worker.init_device.return","slot":true,"evidence_scope":"model_runner_plan"}
[KV_GUARD] kv.bind {"trace_id":"0123456789abcdef0123456789abcdef","evidence":"scheduler_plan","num_scheduled_tokens":{"req-1":2},"total_num_scheduled_tokens":2,"scheduled_new_reqs":[{"req_id":"req-1","block_ids":[[5]],"num_computed_tokens":0,"replay_start":0}]}
[KV_GUARD] kv.write {"trace_id":"0123456789abcdef0123456789abcdef","rank":0,"req_ids":["req-1"],"evidence":"model_runner_plan","execution_mode":"NONE","group_id":0,"block_size":16,"kernel_block_size":16,"num_tokens":2,"query_start_loc":[0,2],"positions":[0,1],"slot_mapping_scope":"local_tokens","slot_mapping":[80,81]}
[KV_GUARD] kv.read {"trace_id":"0123456789abcdef0123456789abcdef","rank":0,"req_ids":["req-1"],"evidence":"model_runner_plan","execution_mode":"NONE","group_id":0,"block_size":16,"kernel_block_size":16,"seq_lens":[2],"block_table":[[5]]}
[KV_GUARD] boundary {"trace_id":"0123456789abcdef0123456789abcdef","rank":0,"boundary":"worker.output","phase":"observed","evidence":"native_result","req_ids":["req-1"],"req_id_to_index":{"req-1":0},"num_output_tokens":{"req-1":1}}
```

### Events

| Event | Information to inspect |
| --- | --- |
| `kv.enabled` | Enablement, process rank, and check failure action |
| `kv.bind` | Scheduled requests, block bindings, token budgets, and scheduling information for completion, preemption, resumption, copying, and zeroing |
| `kv.write` | Write slots and token positions specified in model inputs for each KV Cache group; placeholder inputs, such as dummy execution, use `evidence=dummy_plan` |
| `kv.read` | Read block tables and sequence lengths specified in model inputs for each KV Cache group |
| `boundary` | Inputs and outputs at inference stages; `boundary`, `evidence`, and `phase` identify the context |
| `kv.violation` | A KV Trace check failure, with its type in `reason`, covering request associations, read/write locations, sampling counts, and placeholder inputs |
| `kv.error` | An inference exception, described by `error` and, when available, `error_type` |

### Key fields

| Field | Meaning and usage |
| --- | --- |
| `trace_id` | Correlation ID for a scheduling step, used to collect records from the Scheduler, execution processes (Workers), and read/write locations |
| `req_id` / `req_ids` / `request_id` | Request identifiers in scheduling entries, batch lists, and some failure records, respectively |
| `rank` | Logical ID of a distributed execution process, used to identify the process executing a request |
| `dp_rank` | Data parallel instance ID; each instance processes its own request batches |
| `group_id` | KV Cache group ID, starting from 0, used to distinguish cache groups in the model |
| `num_scheduled_tokens` | Per-request token budget for the current step |
| `query_start_loc` | Request boundaries in the batch token array. For example, `[0,2,5]` assigns `[0,2)` and `[2,5)` to two requests |
| `positions` / `seq_lens` | Token positions within request sequences and sequence lengths for this step |
| `block_ids` / `block_table` | Scheduled cache blocks and the blocks specified for reading in model inputs; inspect the corresponding cache group and request row |
| `slot_mapping` | Per-token write slot specified in model inputs; `-1` denotes a padding (PAD) slot |
| `block_size` | Tokens per cache block managed by the Scheduler; `block_ids` uses these block IDs |
| `kernel_block_size` | Tokens per cache block used for model reads; `block_table` uses these block IDs |
| `evidence` / `phase` | Record context, such as scheduling records (`scheduler_plan`), model execution inputs (`model_runner_plan`), dummy inputs (`dummy_plan`), or result observation (`observed`) |
| `coverage` | Field completeness for KV transfer records. `selected_public_fields` means available public fields were recorded; `not_expanded` provides only the metadata type and available request identifiers |
| `execution_mode` | Mode used for this step's model input: `NONE` for eager and `FULL` for full-graph execution. Prefill in a FULL service can also use `NONE` |
| `slot` / `evidence_scope` | With slot checks enabled, the Worker includes `slot=true` and `evidence_scope=model_runner_plan` in `kv.enabled`. The checks cover write locations specified in model inputs |
| `audit` | Check category in `kv.violation`. Processes with slot checks enabled emit `audit=slot`. Use `reason` for the specific failure type |
| `expected_slot` / `actual_slot` | Authorized slot and model-input slot. Use `request_id` and `token_index` to locate the difference |
| `slot` / `capacity` | Slot involved in a conflict or bounds error, and total cache capacity. For `capacity=1024`, valid slots are 0 through 1023 |
| `source` | Location source: `scheduler` identifies the scheduled target and `execution` identifies the model-input target |

## Result Analysis

### 1. Check whether KV Trace and slot checks are enabled

```shell
grep -F '[KV_GUARD] kv.enabled ' server.log
grep -E '\[KV_GUARD\] kv\.(violation|error) ' server.log
```

`kv.enabled` confirms that KV Trace is active in the corresponding process. Check the record with `boundary=worker.init_device.return` for the rank in question. A value of `slot=true` means slot checks are active. An omitted `slot` field means that only basic KV Trace is active. Analyze `kv.error` using `error` and the service exception stack.

### 2. Collect context by step, request, and rank

Take the `trace_id` from the failure record and filter the step's logs:

```shell
grep -F '"trace_id":"0123456789abcdef0123456789abcdef"' server.log
```

Replace the example ID with the actual value, then locate related records using `request_id`, `req_ids`, `rank`, and `group_id`. To follow a request across steps, search for its identifier:

```shell
grep -F '"req-1"' server.log
```

Logs from multiple processes can interleave; organize records by their correlation fields. For a `null` `trace_id`, use the record's process, rank, `boundary`, and timestamp to inspect its context.

### 3. Compare scheduled blocks and read/write locations

Read records for the same step as `kv.bind → kv.write / kv.read → boundary`:

1. In `kv.bind`, identify the request, token budget, and `block_ids` for its KV Cache group. For continuing requests, combine the previous block list with `scheduled_cached_reqs.new_block_ids` to obtain the current list. For requests in `resumed_req_ids`, use the current step's block list.
2. In `kv.write`, use `req_ids` and `query_start_loc` to locate the request's token range, then compare `positions` and `slot_mapping`.
3. In `kv.read`, inspect `block_table` and `seq_lens` for the same request, rank, and group. When `block_size` equals `kernel_block_size`, compare block IDs directly; when they differ, first convert using the respective block sizes.
4. In result `boundary` records, inspect requests and output token counts. `phase=observed` at `worker.output` means the Worker has observed a result; assess the final service status together with check logs and exception stacks.

In the single-card [log example](#kv_trace_log_example), the block size is 16 and positions 0 and 1 use block 5. Their slots are `5 × 16 + 0 = 80` and `5 × 16 + 1 = 81`. `seq_lens=[2]` gives a sequence length of 2 for this request in this step.

For a single-card case with different block sizes, such as `block_size=16` and `kernel_block_size=8`, scheduled block 5 corresponds to blocks 10 and 11 in `block_table`, covering slots 80–87 and 88–95. Compare `block_ids=[[5]]` with `block_table=[[10,11]]`; positions 0 and 1 still use write slots 80 and 81.

With a sliding window, which retains only recent context, `block_table` can use 0 for older prefix entries outside the window. Analyze these entries together with the current `positions` and check logs.

### 4. Look up the reason for the active check mode

- With basic KV Trace, look up the `reason` from `kv.violation` under [Basic checks](#kv_trace_basic_reasons).
- Basic checks still run when slot checks are enabled. Filter for `audit=slot` to find failures from those processes, then look up the `reason` under [Basic checks](#kv_trace_basic_reasons) or [Slot checks](#kv_trace_slot_reasons).

```shell
grep -F '[KV_GUARD] kv.violation ' server.log | grep -F '"audit":"slot"'
```

In the single-card [log example](#kv_trace_log_example), changing the first token's write slot in `slot_mapping` from 80 to 96 produces this record:

```text
[KV_GUARD] kv.violation {"reason":"write_target_mismatch","rank":0,"evidence":"boundary_plan","trace_id":"0123456789abcdef0123456789abcdef","request_id":"req-1","group_id":0,"token_index":0,"expected_slot":80,"actual_slot":96,"audit":"slot"}
```

This identifies rank 0, group 0, and batch token index 0 belonging to `req-1`: the token should use slot 80, while the model input specifies slot 96. Compare the cache block IDs in `kv.bind` with the token positions and write slots in `kv.write` to locate the difference for this request. Both check modes can report `write_target_mismatch`. The example has slot checks enabled, so the record includes `audit=slot`.

### 5. Inspect scenario-specific records

Data Parallel (DP) deployment uses multiple instances to process separate request batches. Dummy execution lets an instance participate in parallel computation with placeholder inputs. For these concepts, see the official vLLM [Data Parallel Deployment](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/) guide.

Context parallelism distributes long-sequence computation or cache storage across execution processes. Prefill Context Parallel (PCP) distributes input processing; Decode Context Parallel (DCP) distributes storage of the KV Cache used during generation. For these concepts, see the official vLLM Ascend [Context Parallel Guide](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/context_parallel.html).

| Scenario | Analysis |
| --- | --- |
| Preemption, resumption, copying, zeroing | Inspect `preempted_req_ids`, `resumed_req_ids`, `kv_cache_block_copies`, and `new_block_ids_to_zero` in `kv.bind`, together with bindings from surrounding steps |
| DP dummy execution | In `evidence=dummy_plan` records, inspect `slot_count` (total slots) and `non_pad_slots` (`[index,value]` entries with PAD entries omitted). Ordinary dummy execution uses PAD slots, leaving `non_pad_slots` empty |
| Warmup with null-block redirection | Use `slot=false`. In `evidence=dummy_plan` records, `allow_null_block=true` permits warmup writes to be redirected to the reserved null block. Check that the slots in `non_pad_slots` satisfy `0 <= slot < block_size` |
| Speculative decoding (generate and verify candidate tokens) | Use `slot=false`. Compare `speculative` budgets in `kv.bind` with `num_sampled` (sampled count), `num_rejected` (rejected count), and `query_start_loc` in `evidence=sample_postprocess` records. `association=current_step` identifies current-step results. `observed_call_only` records just this call, with `trace_id=null` |
| PCP / DCP | Inspect the PCP/DCP fields across execution processes. `slot_mapping_scope=pcp_frame` describes the write slot list for the PCP group; compare it using global requests, token associations, and write flags (masks) in `evidence=parallel_context` records. For DCP, use `dcp_local_seq_lens` to inspect this process's read lengths |
| KV transfer | Inspect requests and local/remote cache block lists in `evidence=connector_plan` records. Under the result's `kv_connector_output`, first check `failed_recving` (requests with failed receives) and `invalid_block_ids` (invalid cache block IDs), then assess `finished_sending` (requests with completed sends) and `finished_recving` (requests with completed receives) |

When using Mooncake for disaggregated prefill and decode with `slot=true`, correlate `evidence=connector_plan` and slot failures by `request_id`. Prefill checks exported block bindings. After the read returns, decode checks source addresses, destination addresses, and coverage across the transfer to detect shifts, omissions, and duplicate reads. `raise` latches the failure and stops subsequent processing. `log` records it and continues. Inspect send and receive completion through `kv_connector_output`. Set `VLLM_LOGGING_LEVEL=DEBUG` before service startup to see address details in the Mooncake transfer logs.

Filter `server.log` for `swap_slot` failures and use `direction` and `event_id` to identify the submitted batch. `D2H` identifies offload and `H2D` identifies restore. Compare restored GPU slots through `kv.write` and surrounding `kv.bind` records.

For PD transfer, preemption offload, and restore, look up the `reason` under [Slot checks](#kv_trace_slot_reasons).

## Check Failure Reasons

### Basic checks<a name="kv_trace_basic_reasons"></a>

| `reason` | Meaning | Inspection and action |
| --- | --- | --- |
| `read_block_mapping_mismatch` / `write_block_mapping_mismatch` | A block in the read table or a block corresponding to a write position in the model input differs from the scheduled binding | For the same request and cache group, compare `block_ids` in `kv.bind` with `block_table` in `kv.read` after converting block sizes. For write failures, use `positions` in `kv.write` to locate the relevant table entry |
| `write_target_mismatch` | The model-input write slot differs from the expected slot | Compare `expected_slot`, `actual_slot`, and `token_index`, then inspect the cache blocks in `kv.bind` and locations in `kv.write` |
| `batch_request_mismatch` / `result_request_not_scheduled` | The execution batch has unexpected requests, or the output includes a request outside the schedule for this step | Compare request identifiers in `kv.bind`, `kv.write`, and the result `boundary` |
| `execution_range_mismatch` / `read_length_mismatch` | Execution positions or the token count disagree with the schedule, or the sequence length disagrees with the last token position in this step | Compare the token budget, `query_start_loc`, `positions`, and `seq_lens` |
| `padded_write_target` | A padding region contains a valid write slot | Compare `query_start_loc` with `slot_mapping`. For `slot_mapping_scope=graph_padding`, check the graph padding configuration |
| `dummy_write_target` | Dummy input contains a write slot that the current layout does not allow | Check `non_pad_slots`, `allow_null_block`, and `block_size` in the `evidence=dummy_plan` record |

### Slot checks<a name="kv_trace_slot_reasons"></a>

| `reason` | Meaning | Inspection and action |
| --- | --- | --- |
| `slot_collision` | Two requests use one write slot in the same step | Collect `kv.bind` and `kv.write` by `trace_id`, then use `slot` and `source` to locate the requests and write positions |
| `duplicate_slot_write` | Multiple tokens in one request use the same write slot | Compare the request's `slot_mapping` and `positions` to identify the tokens that use the same slot |
| `slot_out_of_capacity` | The write slot falls outside the cache bounds | Valid write slots range from 0 through `capacity-1`. Use `actual_slot` and `token_position` to locate the bounds error |
| `slot_observation_missing` / `slot_metadata_missing` / `slot_padding_metadata_missing` / `slot_metadata_invalid` | Execution records or metadata required for slot checks are missing or invalid | Confirm `VLLM_USE_V2_MODEL_RUNNER=1` and save the full startup arguments, service versions, and error logs |
| `unsupported_slot_layout` | The cache layout is outside the range supported by slot checks | Review the cache-group information in the error logs. Use `slot=false` to keep basic KV Trace records |
| `unsupported_slot_null_redirect` | The current layout redirects writes to the reserved null block | Use `slot=false` and inspect `dummy_plan` records for warmup with null-block redirection |
| `slot_release_binding_stale` | Cache bindings remain after request release | Use `request_id` to compare surrounding `kv.bind` and release records in the service log |
| `slot_release_inflight` | A release occurs while KV transfer is active | Check send and receive completion in `kv_connector_output`. `raise` raises an error before release. `log` records it and continues |
| `pd_slot_transfer_mismatch` | PD transfer address ranges or coverage counts differ | Compare the request's transfer plan with the Mooncake transfer address records |
| `pd_slot_source_plan_mismatch` / `pd_slot_ownership_mismatch` | The PD export or receive block plan differs from the request's cache bindings | Use `request_id` to compare export and receive block plans with current cache ownership |
| `pd_slot_stale_transfer` | A PD read returns after the original transfer plan has become invalid | Use `request_id` to check for request completion, preemption, or rebinding around the transfer |
| `swap_slot_plan_mismatch` | Source blocks, destination blocks, capacity, or synchronization differ from the offload or restore plan | Use `event_id` and `direction` to compare scheduling and transfer records for the batch |
| `swap_slot_observation_missing` | The batch returns a result with offload or restore plans still unmatched to transfer records | Compare scheduling and native transfer logs for the batch |
| `swap_slot_completion_missing` | The expected completion event was not observed after offload or restore submission | Compare `event_id` and `direction` with the service exception stack |
