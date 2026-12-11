# 基于昇腾的DIT模型inverse算子反向缺失定位与修复实践

本文档介绍基于昇腾的DIT模型inverse算子反向缺失定位与修复实践，记录首步推理结果差异的完整定位过程与修复方案，适用于需要在昇腾NPU上定位模型精度问题的开发者。

## 背景概述

在 DIT 模型的推理过程中，存在一个特殊逻辑：模型需要借助 LBFGS 优化器对自定义 Tensor 进行多次迭代训练，因此推理阶段不仅包含前向计算，还涉及反向传播与参数更新。该过程最终会将推理结果落盘为 JSON 文件，供下游任务使用。在昇腾 NPU 与业界同类方案上运行同一模型时，发现首步推理结果存在较大差异，下游评测结果也不一致。本文记录了完整的精度问题定位过程与修复方案，供类似场景参考。

## 问题现象

- 首步推理结果昇腾 NPU 与业界同类方案差异较大，落盘 JSON 不一致。
- 下游评测结果不一致。
- 推理过程中可观察到优化器相关操作及反向传播过程。

## 定位过程

### 步骤1：初次比对排查前置问题

使用 msProbe 工具采集昇腾 NPU 与业界同类方案首步推理的 DUMP 数据，并进行表格比对。

查找首个差异模块，发现首层 `linear.0.forward.input` 不一致：

![dump表格比对结果，首层linear.0.forward.input不一致](../figures/cases/ascend_dit_inverse_backward_missing_localization/dump_compare_linear_input_diff_1.png)![linear.0.forward.input差异明细](../figures/cases/ascend_dit_inverse_backward_missing_localization/dump_compare_linear_input_diff_2.png)

向上溯源，差异来源于 `mul.__4`，从调用栈看，代码逻辑传入的是 `randn_like` 算子。

**差异点1：比对时 seed 未固定。**

此外，`linear.3` 存在输出 `dtype` 差异：昇腾 NPU 输出为 `float32`，业界同类方案输出为 `bfloat16`。

![linear.3输出dtype差异，昇腾NPU为float32、业界同类方案为bfloat16](../figures/cases/ascend_dit_inverse_backward_missing_localization/dump_compare_linear3_dtype_diff.png)

**差异点2：业界同类方案开启了混合精度，昇腾 NPU 未开启。**

修复上述问题后，DIT forward 输出一致，但落盘 JSON 结果差异仍然很大。

### 步骤2：LBFGS 优化细节排查

进一步分析代码发现，该模型在推理中会使用 LBFGS 优化器对若干自定义 tensor 进行多轮迭代训练，核心逻辑如下：

```python
def optimizer_callback(get_coords=False, get_repr=False, refine=False):
    optimizer.zero_grad(set_to_none=True)
    base_rot_mat = quaternion_to_rotation_matrix(component_quaterion_to_solve)
    if use_entity_frame:  # use
        assert component_non_base_coords_to_solve.shape == (N, C - 1, M, 3)
        component_coords_to_solve_original = torch.cat((
            component_base_coords_to_solve,
            component_non_base_coords_to_solve
        ), dim=-3)
    else:
        component_coords_to_solve_original = component_base_coords_to_solve
    assert component_coords_to_solve_original.shape == (N, C, M, 3)

if use_entity_frame:  # use
        assert base_rot_mat.shape == (N, 1, 3, 3)
        # (N, 1, 3, 3) . (N, C-1, 3, 3) -> (N, C-1, 3, 3)
        all_rot_mat = torch.cat((
            base_rot_mat,
            torch.einsum("njkx,nbcx->nbkc", base_rot_mat, entity_transform_matrix[..., :3, :3])
        ), dim=-3)

sp_slice = slice(0, N) if sp_mgr is None else sp_mgr.get_sp_slice(N)
    all_rot_mat = all_rot_mat[sp_slice]
    assert all_rot_mat.shape == (n, C, 3, 3)
    # Using index-0 slot for frame origin will work even when z repr is sparse:
    # 1. When representing a single atom, the first slot will always be the single atom, so it is also the frame origin
    # 2. When representing a component, the first slot will always be a non-exist virtual atom, which will serve as a floating frame origin to be solved, but will affect stability
    component_coords_to_solve = component_coords_to_solve_original
    frame_origin_idx = 0
    component_frame_to_solve = torch.cat((
        torch.inverse(all_rot_mat),
        component_coords_to_solve[sp_slice, :, frame_origin_idx, :, None]
    ), dim=-1)
    component_frame_to_solve = torch.cat((
        component_frame_to_solve,
        torch.tensor([0, 0, 0, 1], device=component_frame_to_solve.device, dtype=component_frame_to_solve.dtype).expand(
            n, C, 1, 4)
    ), dim=-2)
    assert component_frame_to_solve.shape == (n, C, 4, 4)
    transform_matrix = torch.inverse(component_frame_to_solve)[..., :3, :]
    assert transform_matrix.shape == (n, C, 3, 4)
    if global_symmetry and symmetry_type[0] != "H" and torch.min(component_count).item() == C:
        pred_xyzs = torch.einsum("ijkx,abcx->iajbkc",
                                 torch.nn.functional.pad(component_coords_to_solve, (0, 1), "constant", 1),
                                 transform_matrix[:, :1, :3, :])
        assert pred_xyzs.shape == (N, n, C, 1, M, 3)
    else:
        pred_xyzs = torch.einsum("ijkx,abcx->iajbkc",
                                 torch.nn.functional.pad(component_coords_to_solve, (0, 1), "constant", 1),
                                 transform_matrix[:, :, :3, :])
        assert pred_xyzs.shape == (N, n, C, C, M, 3)
    pred_xyzs_n = (torch.norm(pred_xyzs, p=2, dim=-1) + eps) ** -sym_merge_weight_power
    pred_xyzs = torch.cat((
        pred_xyzs,
        torch.norm(pred_xyzs, p=2, dim=-1, keepdim=True)
    ), dim=-1)
    loss = ...
    return loss
```

落盘结果来源于 `component_base_coords_to_solve` 变量，其初始值为 `randn`，随后作为 `param` 送入优化器，在 `step` 循环中不断更新。

修复步骤1中的问题后，重新采集该函数内的前反向 DUMP 数据进行比对：

![优化函数内前反向DUMP数据比对结果](../figures/cases/ascend_dit_inverse_backward_missing_localization/dump_compare_fwd_bwd_diff.png)

观察 backward 过程，`pad133` 输出一致，但 `cat147` 输入不一致。根据调用栈分析代码与算子的对应关系如下：

![调用栈分析代码与算子的对应关系](../figures/cases/ascend_dit_inverse_backward_missing_localization/stack_code_op_mapping.png)

排查发现，昇腾 NPU 上 `inverse` 算子不支持 autograd，导致反向传播出现差异。查看 `inverse` 数据也能发现，昇腾 NPU 上 `requires_grad` 属性为 `False`：

![inverse算子数据，昇腾NPU上requires_grad为False](../figures/cases/ascend_dit_inverse_backward_missing_localization/inverse_requires_grad_false.png)

## 修复与根因

### 修复方案

短期验证：将 `inverse` 算子切换到 CPU 执行。

最终修复：升级PTA和CANN版本至最新版本后，通过以下方式解决：

1. PTA 按照 `inverse` 底层小算子（`linalg_inv_ex`）的逻辑配置前反向。当前底层反向小算子均已支持，不依赖 `inverse` 算子本身，可解决缺失反向的问题。
2. `inverse` 属于过度适配的 API，应适配的 API 是 `linalg_inv_ex`，走原生前反向逻辑，与原生行为对齐。同时提供 `linalg_inv_ex` 对应的 `aclnn` 接口，由 PTA 进行适配。

### 验证结果

修复后，昇腾 NPU 与业界同类方案首步推理结果一致，评测结果精度达标。

### 根因总结

旧版本中昇腾 NPU 的 `inverse` 算子不支持 autograd，导致反向传播行为与业界同类方案不一致：

- 昇腾 NPU 旧版本 `inverse` 不支持 autograd，部分梯度回传为 0，与 `pad133` 的梯度叠加后产生偏差。
- 业界同类方案中 `inverse` 支持 autograd，回传正常梯度，与 `pad133` 的梯度正常叠加。

升级后PTA和CANN版本后，`inverse` 的反向行为与业界同类方案对齐，问题解决。
