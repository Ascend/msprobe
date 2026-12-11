# 昇腾 NPU 大模型训练 bigop 反向累加序不一致精度不对齐的定位与解决

## 背景概述

在昇腾 NPU 大模型训练中，bigop（全手写前反向的展开算子重写实现）是优化关键模块计算的重要方式。开发中其精度无法与非 bigop 路径 bitwise 对齐，且每次运行结果有细微差异，初期被误判为算子确定性问题。本文记录了借助 dump 工具 mix 模式特性，将问题收敛到反向梯度累加序不一致，最终定位到多余括号改变浮点累加结合序的排查过程，为类似精度问题提供参考。

## 1、问题背景

开发人员在开发 bigop 特性（将 TransformerLayer 所有模块全部采用手写前反向的方式）时，bigop 与非 bigop 精度无法对齐，而且每次结果都有细微差异。dump 整网数据发现 rms_norm 反向输出个别点位不一致，初期怀疑算子确定性问题，组织算子相关团队共同攻关。

![dump整网数据比对：rms_norm反向输出个别点位数值不一致，其余点位一致](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/dump_rmsnorm_backward_diff.png)

## 2、问题定位

### 2.1 先期排查：数据对比、确定性开关、换小算子，排除算子确定性问题

**现象**：第一步 loss 可与非 bigop 实现 bitwise 对齐，但第一步 grad_norm 无法对齐，非 bigop 与 bigop 存在细微差异，异常值仅出现在最后 1 个 bit 上。dump 整网 tensor 分析，rms_norm 自动反向与直调方式输入相同、输出有个别点位不一致，差异仅最后 1 个 bit；机器每天更换、多机并发验证均能复现，排除硬件因素。

![rms_norm自动反向与直调输出对比：输入相同，个别点位输出不一致，差异仅末1个bit](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/dump_rmsnorm_bwd_bit_diff_1.png)
![同一对比的另一处点位截图：rms_norm反向输出异常点位差异量化，偏差集中在最后1个bit](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/dump_rmsnorm_bwd_bit_diff_2.png)

**确定性排查**：rms_norm 单算子验证在 seed_all(mode=True) 下结果可固定、(mode=False) 下固定不住，怀疑模型运行时未开启确定性；进一步排查发现模型/框架在开启 dump 时会自动置 seed_all(mode=False)，与确定性计算冲突。修复后多次运行可固定，但 grad_norm 无法对齐问题依旧。

![确定性排查截图1：seed_all(mode=True)下rms_norm单算子多次运行输出可固定](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/seedall_determinism_check_1.png)
![确定性排查截图2：seed_all(mode=False)下rms_norm单算子多次运行输出无法固定](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/seedall_determinism_check_2.png)
![确定性排查截图3：开启dump自动置seed_all(mode=False)后grad_norm的输出变化](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/seedall_determinism_check_3.png)
![确定性排查截图4：修复dump与确定性开关冲突前后的grad_norm数值对比](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/seedall_determinism_check_4.png)
![确定性排查截图5：确定性开关排查后多次运行grad_norm数值一致的验证结果](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/seedall_determinism_check_5.png)

**换小算子**：将 rms_norm 由融合算子更换为小算子，问题依然存在（不开 dump 与开启 dump 时 grad_norm 仍存在末 bit 差异，故障现象不变），**排除 rms_norm 算子确定性问题**。

![rms_norm由融合算子更换为小算子后grad_norm对比：仍存在末1个bit差异，现象不变](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/small_op_replace_gradnorm_diff.png)

### 2.2 关键观察：开启 dump 后，非 bigop 反而与 bigop 对齐

下图为开关 dump、开关 seed_all 四种组合的 grad_norm（自上而下）：

1. 非 bigop + seed_all(False) + dump
2. 非 bigop + seed_all(True) + dump
3. bigop
4. 非 bigop + seed_all(False) + 不开启 dump

![四条grad_norm曲线自上而下对比：开dump时非bigop与bigop完全对齐，不开dump时不一致](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/gradnorm_dump_seedall_combinations.png)

**关键观察：不开 dump 时，bigop 与非 bigop 无法对齐；一开 dump，非 bigop 的 grad_norm 立即变为与 bigop 完全一致（bitwise 对齐）。** 且该影响是稳定的（开两次、关两次结果一致）。

这个异常现象正是后续定位的突破口——它提示 dump 工具对结果的影响不是"弄坏"，更可能是把某种计算维度扰动到了与 bigop 一致。搞清楚 dump 到底改变了什么，就能找出 bigop 的差异根源。

### 2.3 确认 dump 的影响：mix 模式 hook 改变反向梯度累加序

对 dump 工具做代码二分：

- 只开启**激活值梯度 hook** 才会对结果产生影响，与工具中的 .item() 方法无关；
- **L1 级别不产生差异，mix 级别才产生差异**。

与工具团队确认原因：采用 mix 级别 dump 时，会在 Module 前后插入一个虚拟节点用于数据的搬运和转移，导致**反向梯度累加序发生变化**——这是 **torch 原生 Module hook 的特性，业界同类平台上同样存在**。

![mix级别dump在Module前后插入虚拟节点，导致反向梯度累加序发生变化的结构示意](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/mix_hook_grad_accumulation_order.png)

在代码二分的同时，手动给 rms_norm 挂模块级 hook 沿反向向前二分：前 6 个 rms_norm 的输入输出均一致，q、k 的 grad 为 rms_norm 反向第一个输出（已确认一致），再核到 grad_v（v 作用于 fa，取 fa 反向输出）也一致。由此确认：**开 dump 前后各张量数值本身没有变化，唯一变化的是 rms_norm 梯度求和（grad_q + grad_k + grad_v + grad0_output）的累加序。**

> dump 工具对结果的全部影响，就是"改变反向梯度累加序"这一项，没有数值上的任何干扰。

### 2.4 反向利用该特性，定位到 bigop 累加序问题

结合 2.2 的关键观察可以推出：既然 dump 对结果的全部影响只有累加序，且 **开 dump 后非 bigop 恰好与 bigop 对齐**，那么 bigop 与非 bigop（不开 dump）的差异根源**必然也是累加序**——bigop 的累加序恰好等于"被 hook 打乱后的非 bigop 累加序"。问题方向由此收敛到 bigop 的累加序实现上。

**手动模拟累加序**：分别用 L1 / mix 级别 dump 整网 tensor，两种结果的 grad_q、grad_k、grad_v、grad0_output 均可在极小容差下 allclose，而 grad_rms_input 不同。手动累加发现两边的累加序确实不同：

- **非 bigop（不开 dump）**：grad_rms_input = grad_v + grad_k + grad_q + grad0_output
- **bigop（以及非 bigop 开 dump）**：grad_rms_input = grad0_output + grad_v + grad_k + grad_q

![手动累加比对：非bigop与bigop的grad_rms_input四个梯度分量累加顺序差异示意](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/manual_accumulation_order_diff.png)

**检查 bigop 代码并修正**：bigop 反向实现里多写了一对括号，改变了浮点加法结合序：

```python
## 修改前（错误累加序）
grad0_output.bfloat16() + (grad_v + grad_k + grad_q)
## 修改后（与非 bigop 一致）
grad0_output.bfloat16() + grad_v + grad_k + grad_q
```

修改后，**第一步 grad_norm 与非 bigop 实现 bitwise 对齐**：

![修复多余括号后首次grad_norm比对：与非bigop实现逐位对齐，末bit无差异](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/gradnorm_bitwise_aligned_1.png)
![grad_norm对齐验证：多次运行下bigop与非bigop保持逐位一致的数值明细](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/gradnorm_bitwise_aligned_2.png)

**代码复现**：对 net2 挂 register_full_backward_hook 后 grad 确实不一样，复现了"Module hook 改变反向梯度累加序"现象。

![代码复现结果：net2挂register_full_backward_hook后梯度数值改变，验证hook影响累加序](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/backward_hook_repro_code.png)

### 2.5 定位结论

**根因：bigop 反向实现中梯度累加序与非 bigop 不一致。** `grad0_output.bfloat16() + (grad_v + grad_k + grad_q)` 中多余的一对括号改变了浮点数加法结合序，导致最终 grad_norm 与非 bigop 出现仅最后 1 个 bit 的差异，无法 bitwise 对齐。这是 **bigop 实现问题，并非算子确定性问题**。

**dump 工具的作用**：mix 模式 hook 改变反向梯度累加序是 torch 原生特性（业界同类平台上同样存在），本身不改变任何数值。正是这一特性让非 bigop 在开 dump 时与 bigop 对齐，**把问题收敛到"累加序"这一维度，从而帮我们发现了根因**。

## 3、解决方案

根因是 rms_norm 反向做梯度聚合时，bigop 实现多写了一对括号，改变了浮点加法结合序。修复方式为去掉该括号，按与框架自动反向一致的顺序逐项累加：

```python
## 修改前：多一层括号，等价于先算 (grad_v + grad_k + grad_q)，再与 grad0_output.bfloat16() 相加
rms_grad = grad0_output.bfloat16() + (grad_v + grad_k + grad_q)

## 修改后：与框架自动反向一致的累加序
rms_grad = grad0_output.bfloat16() + grad_v + grad_k + grad_q
```

> 关键点：bigop 手写反向在聚合同一张量的多个上游梯度时，浮点累加的**结合顺序**必须与框架自动反向完全一致。多余括号、中间变量、`sum()`/`torch.add` 的组合方式等，都可能改变结合序，并在 grad_norm 等聚合量上体现出最后 1 个 bit 的差异。

## 4、总结与建议

- **手动模拟累加序是定位此类问题的核心方法**：对同一份整网 tensor 手动模拟不同累加序并与最终结果比对，即可确定实际累加序；配合"L1 不改变累加序、mix 改变累加序"的对照实验，可快速把差异定位到具体算子与位置。
- **dump 工具 mix 模式的特性可以当作定位探针**：mix 级别 hook 会改变反向梯度累加序（torch 原生 Module hook 特性），当现象表现为"开/不开工具结果不同"时，优先思考是否属于累加序类问题——改变累加序恰好能暴露这类精度不一致的根因。
- **对比较小的误差，需用高精度手段确认**：dump 工具的统计值精度可能不够，需手动 save tensor 或打印 double 下的 norm 值。如 npu_rms_norm.9.backward 的输入其实已存在细微差异，而工具统计数据显示输入一致，易对定位造成误导。

![dump工具统计norm值与double精度手动打印值对比：统计显示一致，实际输入有细微差异](../figures/cases/ascend_bigop_backward_accumulation_order_misalignment/high_precision_tensor_norm_diff.png)

- **排查确定性先确认开关**：seed_all(mode=True)、torch.use_deterministic_algorithms(True)、export HCCL_DETERMINISTIC=1，并在 plog 中查看 GetDeterministic state 是否为 1；注意部分框架开启 dump 时会自动置 seed_all(mode=False)，与确定性计算冲突。
- **换小算子可快速区分是否为融合算子问题**。

