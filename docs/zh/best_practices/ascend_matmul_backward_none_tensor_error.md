# 昇腾 NPU 训练 matmul 反向报错 Expected a proper Tensor but got None 的定位与两种解法

## 背景概述

在昇腾 NPU 模型训练中，报错 `Expected a proper Tensor but got None` 通常出现在反向传播阶段。本文记录了一次 matmul 反向报错的完整排查过程：结合 msprobe dump 调用栈分析与报错语义分析，快速锁定报错位置，并给出两种可行的处理方法，为类似场景提供参考。

## 问题现象

训练现场，模型侧报错 `Expected a proper Tensor but got None`，而该模型在业界同类处理器环境下可以正常运行。

![image](../figures/cases/ascend_matmul_backward_none_tensor_error/matmul_backward_error.png)

## 根因定位及代码分析

### 思路1：与业界同类环境对比，dump 调用栈分析

借助 msprobe dump 工具开展分析。该工具将 torch API 算子封装为 module，注册前向、反向 hook 以采集数据，可对比两次相同算子的前反向统计值，查看两侧行为和计算差异。以 matmul.12 为例，其前向数据统计量差异不大。

![image](../figures/cases/ascend_matmul_backward_none_tensor_error/matmul_forward_stats_compare.png)

1. 从反向比对效果来看，两侧都存在反向输入为 None 的情况，但昇腾 NPU 侧因报错提前退出采集。
   
   ![image](../figures/cases/ascend_matmul_backward_none_tensor_error/backward_none_input_compare.png)
2. 设置环境变量 `export MSPROBE_LOG_LEVEL=0` 后，可在每个算子 Hook 执行完时给出提示，以此定位工具中断采集的位置。
   
   ![image](../figures/cases/ascend_matmul_backward_none_tensor_error/msprobe_log_level_trace.png)
3. 找到中断算子后，通过算子名在 `stack.json` 中查找该算子前向执行的堆栈。
   
   ![image](../figures/cases/ascend_matmul_backward_none_tensor_error/stack_json_lookup.png)
4. 对疑似算子执行 to CPU 验证，确认结果是否改变：
   
   ```python
   x = torch.matmul(p_attn, value)
   x = torch.matmul(p_attn.cpu(), value.cpu()).npu()
   ```

### 思路2：从报错语义分析

- 添加环境变量 `export TORCH_SHOW_CPP_STACKTRACES=1`，可以看到报错发生在 `matmul_backward`。
  
  ![image](../figures/cases/ascend_matmul_backward_none_tensor_error/cpp_stacktraces_error.png)
- 报错 `Expected a proper Tensor but got None` 为 unpack 函数中的校验，多出现在分发和绑定前反向的地方。有前反向绑定的 API，会在前向中加入 unpack。昇腾 NPU 侧跑不通而业界同类环境能跑通，怀疑是因为昇腾侧多支持了 `matmul_double_backward`，导致 `matmul_backward` 上多了 unpack 校验，从而将反向输入 None 校验出来。
  
  ![image](../figures/cases/ascend_matmul_backward_none_tensor_error/unpack_validation_analysis.png)
- 相关流程说明：所有 aten 的分发在 `pytorch/torch_npu/csrc/aten/CustomRegisterSchema.cpp` 和 `pytorch/torch_npu/csrc/aten/RegisterNPU.cpp` 中，其中 custom 在前者，official 在后者；有正反向绑定的 aten 会先走到 `pytorch/torch_npu/csrc/aten/VariableTypeEverything.cpp`，用于绑定正反向。

## 根因确认及验证

### 说明

在训练中 matmul 反向输入为 None 时，即使不报错，后续传播虽然能跑通但梯度均为 None，属于非预期的异常训练情况，故 NPU 上做报错处理属于正常设计。若需规避报错，可通过以下两种方式。

### 方法1（对应思路1）

根据调用堆栈找到正向 matmul 的位置，将算子输入切到 CPU 计算后再传回（to CPU），训练可跑通。

### 方法2（对应思路2）

去掉 `matmul_backward` 和 `matmul_double_backward` 的前反向绑定，训练可跑通。

## 总结

本文通过「dump 调用栈定位」与「报错语义分析」两条路径确认了问题：`Expected a proper Tensor but got None` 出现在 `matmul_backward` 的反向输入为 None 时。在训练中 matmul 反向输入为 None 时报错**属于正常设计**。若需规避该报错，文中给出了两种方法，实际使用时可按场景选择。

