# msprobe Megatron NaN 监控（训练侧采集，beta）

给 Megatron 训练进程加一个轻量的 NaN/Inf 监控：不改动训练逻辑，复用 Megatron
原生的 loss/gnorm 检查结果，并在流水线并行（PP）的前向边界新增两处检查
（pp_input / pp_output）。所有检查结果由后台线程异步回收，写入本地 JSONL
文件（滚动窗口），同时以 Prometheus textfile 格式发布 `.prom` 指标——节点上
已有的 node_exporter 采集链路可以直接抓取，监控侧不需要新增任何服务。

监控对训练的影响刻意控制在最低：插桩共 4 个文件、11 个钩子，全部带 no-op
守卫——msprobe 未安装或未启用时，训练路径上只剩几次布尔判断。

- 插桩补丁：`python/msprobe/pytorch/megatron_nan_monitor/megatron.patch`
- 运行模块：`python/msprobe/pytorch/megatron_nan_monitor/`（安装方式见下文）
- 单元测试：`test/msprobe_test/core_ut/megatron_nan_monitor_ut/`

## 环境要求：仅支持特定的 Megatron-LM 版本

**本补丁只适配 Megatron-LM `dev@1dcf0dafa`。** 补丁按代码锚点定位，对其他
版本不做保证。应用前请先按后文的步骤执行 `git apply --check` 校验：校验
不通过（锚点冲突）即为版本不匹配，补丁无法自动应用。

训练环境推荐直接使用 vime 官方 NPU 镜像准备（见第一步）：其中内置的 Megatron-LM
正是适配版本，且已包含 NPU 侧运行所需的全套适配。

## 安装与打补丁

### 第一步：准备训练环境（vime 官方 NPU 镜像）

[vime](https://github.com/vllm-project/vime) 官方发布的 NPU 镜像中，`vime-8a940bf-a2`
内置了 Megatron-LM `dev@1dcf0dafa` 及配套 NPU 适配补丁，与本补丁的
版本要求一致，部署即可使用：

```bash
docker pull quay.io/ascend/vime:vime-8a940bf-a2
# 内网可走镜像源：docker pull quay.nju.edu.cn/ascend/vime:vime-8a940bf-a2
```

- tag 末尾的 `-a2` 对应 Atlas A2（910B 系列）主机；
- 镜像内 Megatron-LM 位于 `/root/Megatron-LM`，NPU 适配补丁已应用，后续步骤
  在容器内进行即可；
- 起容器并挂载 NPU 设备后，建议先做一次算子自检（应输出 `ADD_OK`）：

```bash
python3 -c "import torch, torch_npu; a = torch.randn(1024, device='npu'); print('ADD_OK', (a+1).sum().item())"
```

- **不要**改用滚动更新的 `vime-a2-latest` / `vime-latest`：其中的 Megatron-LM 随
  上游演进，不保证仍在 `dev@1dcf0dafa` 的适配范围内，请使用上面带 commit 的 tag。

> 注：若不使用上述镜像而自行准备 NPU 训练环境，除 Megatron-LM 源码树外，还需要
> NPU 适配补丁集以及 MindSpeed、MegatronAdaptor、TransformerEngineNPU 等配套组件
> 的指定版本与安装步骤，不在本文档范围内。

### 第二步：安装 msprobe（源码安装，在训练环境内）

从源码安装：

```bash
git clone https://gitcode.com/Ascend/msprobe.git
pip install ./msprobe
```

安装完成后确认模块可用：

```bash
python3 -c "from msprobe.pytorch.megatron_nan_monitor import megatron_nan; print('ok')"
```

### 第三步：给 Megatron-LM 打补丁

```bash
# 1) 进入你的 Megatron-LM 源码树根目录
#    （即包含 megatron/ 子目录和 pretrain_gpt.py 的那一层；vime 镜像内即
#     /root/Megatron-LM。补丁必须在树内执行，在其他目录运行会报
#     "megatron/training/training.py: No such file or directory"）
cd /path/to/Megatron-LM

# 2) 定位补丁文件（二选一）
#    a. 从刚 clone 的 msprobe 源码仓取（推荐，路径直观）：
PATCH=/path/to/msprobe/python/msprobe/pytorch/megatron_nan_monitor/megatron.patch
#    b. 从 pip 安装后的包内取（自动定位）：
PATCH=$(python3 -c "import msprobe.pytorch.megatron_nan_monitor as m,os;print(os.path.dirname(m.__file__))")/megatron.patch

# 3) 先校验，通过后再实际应用
git apply --check $PATCH && git apply $PATCH
```

应用成功后 `git status` 会看到 4 个文件被修改：

- `megatron/training/training.py`
- `megatron/core/pipeline_parallel/schedules.py`
- `megatron/core/rerun_state_machine.py`
- `megatron/core/distributed/param_and_grad_buffer.py`

需要回退时：`git apply -R $PATCH`。

## 开启监控

打完补丁后，在原有训练启动命令前设置环境变量即可，训练拉起命令本身不变：

```bash
export MSPROBE_NAN_ENABLE=1                    # 必设：总开关，1表示开启监控
export MSPROBE_NAN_RUN_ID=<单点生成的 run_id>  # 必设：一次训练的唯一标识，全 rank 同值
export MSPROBE_NAN_OUT_ROOT=~/nan_monitor      # 可选：输出根目录，默认 ~/nan_monitor
export MSPROBE_NAN_TEXTFILE_DIR=<目录>         # 可选：.prom 发布目录，默认 $MSPROBE_NAN_OUT_ROOT/textfile
export MSPROBE_NAN_RETAIN_STEPS=20             # 可选：JSONL 滚动窗口大小，默认 20
torchrun pretrain_gpt.py <原有参数不变>
```

几点说明：

- 不设 `MSPROBE_NAN_ENABLE` 时监控完全旁路，训练行为与未打补丁一致；
- `MSPROBE_NAN_RUN_ID` 必须由启动脚本单点生成后统一注入，不能让各 rank 各自
  生成——否则一次训练的证据会分裂到多个 run_id 下，无法配对分析；
- `MSPROBE_NAN_TEXTFILE_DIR` 必须是**节点本地路径**（本地磁盘），不能指向
  NFS/共享存储：`.prom` 文件名只含 rank 号（不含节点名），多节点共用同一
  共享目录会互相覆盖文件、instance 归属错乱。

**每个节点同时只跑一个开启监控的训练作业**：`.prom` 文件按 rank 命名，同一
节点上的第二个作业会覆盖前者的指标文件。

## 输出在哪

```text
$MSPROBE_NAN_OUT_ROOT/
├── runs/<run_id>/rank_<R>/
│   ├── meta.json            # 身份信息：run_id/rank/node_id/dp/pp/tp/拓扑/启用点位
│   └── steps/step_N.jsonl   # 原始检查行（每 rank 每 step 一个文件；滚动保留最近 X 步）
└── textfile/
    ├── msprobe_nan_rank_<R>.prom     # 该 rank 的指标（原子替换发布）
    └── msprobe_nan_world_size.prom   # 本次训练的 rank 总数（world size）
```

对接标准采集链路：把 `MSPROBE_NAN_TEXTFILE_DIR` 指向节点上 node_exporter 的
`--collector.textfile.directory` 目录即可。textfile 是 node_exporter 的标准机制，
Prometheus/Grafana 侧按既有监控部署组织即可，不在本文档范围内。

## 数据格式

### JSONL 检查行（`steps/step_N.jsonl`，每行一个 JSON 对象）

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

每个 pass 结束时追加一行控制行：
`{"type":"step_end","step":S,"pass_id":P,"missing":M}`

### .prom 指标族（固定规模，22 个族）

| 族 | 触发条件 | 说明 |
|---|---|---|
| `msprobe_nan_missing_checks_total` | 恒在 | 缺检行计数 |
| `msprobe_nan_output_errors_total{sink}` | 恒在 | 输出错误计数（sink=jsonl/prom） |
| `msprobe_nan_last_completed_step` | 恒在 | 最后完成 step |
| `msprobe_nan_last_update_seconds` | 恒在 | 最后状态更新时间 |
| `msprobe_nan_run_finished` | 恒在 | 1=有界收尾完成 |
| `msprobe_nan_expected_ranks{run_id,node_id}` | 恒在 | 本次训练的 rank 总数（world size） |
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

公共 label：`run_id`、`node_id`、`rank` 恒在；`dp`/`pp`/`tp`/`cp` 按点位族附带
（gnorm 无 stage label）。无异常时 first_anomaly/candidate 族不产生序列
（不伪造零值）。

## 插桩点位参考（版本移植时用）

各 rank 实际启用的点位集合见 `meta.json` 的 `enabled_points` 字段。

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

- 逻辑 stage = VPP chunk id（`vp_stage`，非 VPP 的 1F1B 路径恒 0）；首逻辑 stage
  无 `pp_input`、末逻辑 stage 无 `pp_output`（结构性不适用，非"未检查"）；
- 原生 loss/gnorm 观测按**消息前缀精确匹配**分类，锚定 Megatron
  dev@1dcf0dafa 的文案；其他版本消息不匹配时不观测该点位（如实缺行，
  不伪造结果）；
- 原生判定未执行（首 step 门闩 / rerun pass 的比较路径 / 原生开关关闭）时，
  step_end 为启用点位补写 `native_not_checked` 行。
