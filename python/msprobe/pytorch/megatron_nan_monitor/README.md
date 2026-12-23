# msprobe Megatron NaN 监控——训练侧采集与本地上报（beta）

Megatron 训练进程内的最小 NaN 监控：复用原生 loss/gnorm 检查结果，新增
PP 前向边界（pp_input/pp_output）检查；全部检查结果经异步管线回收后
**本地落盘**（原始 JSONL，滚动窗口）并以 **Prometheus 文本格式**发布
（.prom textfile 目录），供标准 node_exporter 采集链路抓取。

- 插桩：`megatron.patch`（4 文件 11 钩子，全部 no-op 守卫——msprobe 缺失
  或未启用时训练零影响）
- 运行模块：随 msprobe 包安装（`msprobe/pytorch/megatron_nan_monitor/`）
- 单元测试：`test/msprobe_test/core_ut/megatron_nan_monitor_ut/`

## 补丁版本与适配

补丁针对 **Megatron dev@1dcf0dafa**（NPU 适配内部树）。应用前先校验：

```bash
git apply --check msprobe/pytorch/megatron_nan_monitor/megatron.patch
# 通过后再实际应用：
git apply msprobe/pytorch/megatron_nan_monitor/megatron.patch
```

- `--check` 不通过（锚点冲突）= Megatron 版本差异过大，补丁打不上——
  需按点位表人工适配钩子位置
- **更隐蔽的情况**：补丁能打上，但原生 loss/gnorm 的消息文案与
  dev@1dcf0dafa 不匹配 → 这两个点位**静默缺行**（不伪造，但也不观测）；
  排查方式见下文"运行确认与排障"

## 使用（训练用户）

设置环境变量后按原方式启动训练（torchrun 命令不变）：

```bash
export MSPROBE_NAN_ENABLE=1                    # 必设：开关
export MSPROBE_NAN_RUN_ID=<单点生成的 run_id>  # 必设：全 rank 同值
export MSPROBE_NAN_OUT_ROOT=~/nan_monitor      # 可选，默认 ~/nan_monitor
export MSPROBE_NAN_TEXTFILE_DIR=<目录>         # 可选，默认 $OUT_ROOT/textfile
export MSPROBE_NAN_RETAIN_STEPS=20             # 可选，滚动窗口 X，默认 20
torchrun pretrain_gpt.py <原有参数不变>
```

- 未设 `MSPROBE_NAN_ENABLE` 时监控完全旁路（插桩点只剩布尔判断）
- 未设 `MSPROBE_NAN_RUN_ID` 时拒绝启用（防止各 rank 自行生成 run_id
  导致证据分裂）；run_id 须由启动脚本单点生成后统一注入

**TEXTFILE_DIR 注意**：必须是**节点本地路径**（本地磁盘），不能指向
NFS/共享存储。原因：每 rank 的 `.prom` 文件名只含 rank 号（不含节点名），
多节点共用同一共享目录会导致文件互相覆盖、instance 归属错乱。如果 home
目录是共享存储，请为每个节点设置独立的本地路径（如
`/dev/shm/nan_textfile` 或 `/tmp/nan_textfile`），或
`$OUT_ROOT` 本身设为节点本地路径。

**同一节点并发约束**：`.prom` 文件名按 rank 命名（`msprobe_nan_rank_<R>.prom`），
同一节点同时运行两个监控训练作业会互相覆盖指标文件（后写者覆盖前者，
`.tmp` 交错可能损坏文件）。**每个节点同时只跑一个开启监控的训练作业**——
与 6047 单训练端口约束一致；上一个 run 结束后即可启动下一个。

## 输出

```ColdFusion
$OUT_ROOT/
├── runs/<run_id>/rank_<R>/
│   ├── meta.json            # 身份：run_id/rank/node_id/dp/pp/tp/拓扑/启用点位
│   └── steps/step_N.jsonl   # 原始检查行（每 rank 每 step；滚动保留最近 X 步）
└── textfile/msprobe_nan_rank_<R>.prom   # 固定规模指标（原子替换发布）
```

对接标准采集链路：把 `MSPROBE_NAN_TEXTFILE_DIR` 指向节点上 node_exporter
的 `--collector.textfile.directory` 目录即可（textfile 为标准机制，
Prometheus/Grafana 侧按既有监控部署组织，不在本示例范围）。

## 运行确认与排障

| 确认项 | 方法 |
|---|---|
| 初始化成功 | `meta.json` 已生成（`$OUT_ROOT/runs/<run_id>/rank_*/meta.json`） |
| 监控在采集 | `ls $OUT_ROOT/runs/<run_id>/rank_*/steps/` 有 step 文件持续增加 |
| 指标在发布 | `grep -c msprobe_nan $OUT_ROOT/textfile/*.prom` 返回非零 |
| 异常/降级 | `grep "\[msprobe-nan\] ERROR:" <训练日志>` |
| 输出完整性 | `msprobe_nan_output_errors_total` 为 0（非零=有写入失败） |
| 检查完整性 | `msprobe_nan_missing_checks_total`（非零=有缺行，看 reason 字段） |

**常见异常与处置**：

- 无 meta.json + 无 `[msprobe-nan]` 日志 → ENABLE 未设或值非 1
- 有 meta.json 但无 step 文件 → 训练尚未完成首个 step（模型加载期）
- `[msprobe-nan] ERROR:` 有输出 → 按日志内容定位（目录权限/磁盘满等）
- `output_errors_total` 非零 → 文件写入失败，检查磁盘空间与目录权限
- loss/gnorm 点位 JSONL 永远无行 → 原生消息文案不匹配（Megatron 版本差异）

## 输出 Schema

### JSONL 检查行字段（每行一个 JSON 对象）

| 字段 | 类型 | 含义 |
|---|---|---|
| `step` | int | 训练 step（0 基） |
| `microbatch` | int/null | 微批号（pp 点位有值；loss 由归因窗口继承；gnorm=null） |
| `pass_id` | int/null | 执行轮次（RSM 状态映射：INITIAL_RUN=0，RERUNNING_IN_PLACE=1；DISABLED 恒 0；读不到=null） |
| `stage` | int/null | 逻辑 stage（VPP chunk id；非 VPP 恒 0；gnorm=null） |
| `point` | string | 点位名：`pp_input` / `pp_output` / `loss` / `gnorm` |
| `tensor_slot` | string/int/null | pp 点位=容器叶路径（"0"、"0.1"）；gnorm=梯度桶号；loss=null |
| `nan` | string | `ok` / `found` / `unknown` |
| `inf` | string | `ok` / `found` / `unknown`（NaN 掩蔽 Inf 时为 unknown） |
| `check_status` | string | `complete` / `missing` |
| `reason` | string/null | missing 时：`ring_overflow` / `submit_error` / `drain_timeout` / `native_not_checked` / `null` |
| `observed_at` | float | 后台回收时间戳（仅展示用，不用于因果排序） |

每 pass 结束追加控制行：`{"type":"step_end","step":S,"pass_id":P,"missing":M}`

### .prom 指标族（固定规模，约 21 个族）

| 族 | 触发条件 | 说明 |
|---|---|---|
| `msprobe_nan_missing_checks_total` | 恒在 | 缺检行计数 |
| `msprobe_nan_output_errors_total{sink}` | 恒在 | 输出错误计数（sink=jsonl/prom） |
| `msprobe_nan_last_completed_step` | 恒在 | 最后完成 step |
| `msprobe_nan_last_update_seconds` | 恒在 | 最后状态更新时间 |
| `msprobe_nan_run_finished` | 恒在 | 1=有界收尾完成 |
| `msprobe_nan_first_anomaly_step{point,stage}` | 首异时 | 首次异常 step |
| `msprobe_nan_first_anomaly_microbatch` | 首异时 | 首次异常微批号 |
| `msprobe_nan_first_anomaly_pass` | 首异时 | 首次异常轮次 |
| `msprobe_nan_first_anomaly_nan{point}` | 首异时 | nan 状态（0=ok/1=found/2=unknown） |
| `msprobe_nan_first_anomaly_inf{point}` | 首异时 | inf 状态 |
| `msprobe_nan_first_anomaly_input_state{point,stage}` | pp_output/loss 首异 | 输入组状态（0=finite/1=nonfinite/2=missing/3=n/a） |
| `msprobe_nan_first_anomaly_observed_at_seconds` | 首异时 | 首异观察时间 |
| `msprobe_nan_point_last_checked_step{point}` | 恒在 | 点位最后检查 step（判 ok/未检查） |
| `msprobe_nan_candidate_step{stage}` | 候选时 | 候选区间 step |
| `msprobe_nan_candidate_microbatch` | 候选时 | 候选微批号 |
| `msprobe_nan_candidate_pass` | 候选时 | 候选轮次 |
| `msprobe_nan_candidate_reason` | 候选时 | 1=区间内产生 / 2=首阶段来源 |
| `msprobe_nan_candidate_input_state` | 候选时 | 候选时输入组状态 |
| `msprobe_nan_candidate_output_nan` | 候选时 | 候选输出 nan 状态 |
| `msprobe_nan_candidate_output_inf` | 候选时 | 候选输出 inf 状态 |
| `msprobe_nan_candidate_observed_at_seconds` | 候选时 | 候选观察时间 |

**公共 label**：`run_id`、`node_id`、`rank` 恒在；`dp`/`pp`/`tp`/`cp` 按点位族附带；gnorm 无 stage label。无异常时 first_anomaly/candidate 族不产生序列（不伪造零值）。

## 插桩点位表（含生命周期钩子）

检查点位（每 rank 实际启用的集合见 `meta.json` 的 `enabled_points`）：

| 点位 | Megatron 位置（插桩钩子） | 张量语义 | 相对通信的检查时机 | 身份来源 |
|---|---|---|---|---|
| `pp_input` | `schedules.py::forward_step_calc_loss` 入口 | 当前逻辑 PP 计算区间**消费的输入**（容器下钻到叶） | `recv_forward` 之后、本段计算之前 | step/microbatch 由调度器传入；pass 来自 RSM 状态 |
| `pp_output` | `forward_step_calc_loss` 返回前 | 当前逻辑 PP 计算区间**产生的输出** | 本段计算之后、`send_forward` 之前 | 同上；末逻辑 stage 不设此点位（其输出即 loss） |
| `loss` | `rerun_state_machine.py::validate_result` 包装 `rejection_func` | 原生 loss 判定张量（末逻辑 stage 逐 microbatch） | DP loss 聚合之前（原生判定原位旁路观测，不新增求值） | microbatch 来自归因窗口；pass 来自 RSM 状态 |
| `gnorm` | 同上（`check_grads` 桶循环提供桶号） | 原生梯度桶 norm（`grad_data.norm(p=2)`） | DP reduce-scatter/all-reduce 之前 | tensor_slot=梯度桶号；pass 来自 RSM 状态 |

生命周期钩子：`training.py::pretrain`（拓扑就绪后 init）、训练结束（close）；
`train_step` 入口与全部退出路径（步骤归因窗口）+ rerun 循环体尾（finish_pass）；
`param_and_grad_buffer.py::check_grads`（桶序号）。

语义规则：

- 逻辑 stage = VPP chunk id（`vp_stage`，非 VPP 的 1F1B 路径恒 0）；首逻辑
  stage 无 `pp_input`、末逻辑 stage 无 `pp_output`（结构性不适用，非"未检查"）
- 原生 loss/gnorm 观测按**消息前缀精确匹配**分类，钉定 Megatron
  dev@1dcf0dafa（NPU 适配树）的文案；其他版本消息不匹配时不观测该点位
  （如实缺行，不伪造结果）
- 原生判定未执行（首 step 门闩 / rerun pass 的比较路径 / 原生开关关闭）时，
  step_end 为启用点位补写 `native_not_checked` 行
