# 基于CANN的昇腾NPU混合精度训练GAN模型Loss为NaN定位与优化实践

## 背景概述

在基于CANN 8.0.0版本的Atlas 800T A2单机八卡昇腾NPU训练环境中，生成对抗网络（GAN）模型采用混合精度策略（FP16 + FP32）训练时，出现 Loss 为 NaN、VGG Loss 收敛停滞、Padv3 报错等异常。本文记录了该问题的排查与定位过程，并给出优化建议，为类似场景提供参考。

## 问题现象描述

### Loss 发散与 NaN 异常

在 CANN 8.0.0 环境下，模型训练至约 210,000 步时，G Loss 和 D Loss 同时出现 NaN 值，训练无法继续。

### 收敛瓶颈

在 CANN 8.0.t63 版本中，从头开始训练时，D Loss 出现上扬趋势，而 G Loss 迅速降至 0，随后整体 Loss 变为 NaN。这表明生成器与判别器之间的博弈失衡，且混合精度配置可能加剧了数值不稳定性。

### 并行训练报错

在单机复现初期状态时，出现 Padv3 报错。单机运行 12 步后报错，尝试通过双卡增加 `--standalone` 参数依然存在问题，表明该问题与并行通信或特定算子实现有关。

![GAN混合精度训练中G Loss与D Loss曲线同时突变为NaN后中断的Loss走势截图](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/loss_nan_phenomenon.png)

![G Loss迅速降至0而D Loss持续上扬、整体Loss最终变为NaN的收敛停滞曲线](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/convergence_stall.png)

![单机复现训练时出现Padv3报错的终端输出截图，可见报错堆栈与关键错误信息](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/padv3_error.png)

## 故障排查与定位过程

### 步骤 1：复现与初步归因

为了定位根因，首先复现了 CANN 8.0.t63 版本下 Loss 异常的状态，并针对两个主要现象进行了代码层面的排查。

**现象一：G Loss 变为 0，D Loss 增大，最终变为 NaN**

- **排查发现**：在配置混合精度初始化时，代码为 `self.gen, self.g_optim = amp.initialize(self.gen, self.g_optim, opt_level="O1", combine_grad=True)`。
- **根因分析**：初始复现时未添加 `combine_grad=True` 参数，导致梯度合并逻辑异常，进而引发数值不稳定。

**现象二：G Loss 增大，D Loss 增大**

- **排查发现**：代码修改过程中，仅对 VGG Loss 部分进行了混合精度处理，并定义了一个独立的 `vggloss` 优化器，但未删除原有的优化器实例。
- **根因分析**：存在多个优化器同时更新参数且未正确配置 `combine_grad=True`，导致梯度更新冲突和 Loss 异常波动。

### 步骤 2：针对性实验与优化

在修正上述基础配置问题后，进行了进一步的实验以优化收敛效果。

**实验 1：特定算子精度控制**

仅对特定的 `conv2d` 算子进行 Cast 操作（精度转换）。

- **结果**：G Loss 减小，D Loss 增大。这表明单纯控制部分算子精度不足以解决整体平衡问题，需结合优化器策略。

**实验 2：优化器替换与亲和性优化**

将优化器替换为 NPU 专用的 `NPUFusedAdam`，并调整混合精度配置。

- **原始 Loss 表现**：

![替换NPUFusedAdam前的原始Loss曲线之一，G Loss与D Loss同时增大且波动明显](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/loss_before_optimizer_change_1.png)

![替换优化器前的原始Loss曲线之二，整体Loss呈持续上扬的发散趋势](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/loss_before_optimizer_change_2.png)

- **修改后 Loss 表现**：

![改用NPUFusedAdam并调整混合精度后的Loss曲线之一，Loss下降平稳且无NaN](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/loss_after_optimizer_change_1.png)

![改用NPUFusedAdam后的Loss曲线之二，G Loss与D Loss趋于收敛、波动减小](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/loss_after_optimizer_change_2.png)

**实验 3：Shape 敏感性与优化器对比**

针对特定 Shape（29, 29）的 `conv2d` 进行 Cast 操作，并对比不同优化器的表现。

- **结果**：

![Shape(29,29)的conv2d做Cast后不同优化器Loss对比曲线之一，波动差异明显](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/shape_cast_optimizer_compare_1.png)

![Shape(29,29)的conv2d做Cast后不同优化器Loss对比曲线之二，收敛速度差异明显](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/shape_cast_optimizer_compare_2.png)

![Shape(29,29)的conv2d做Cast后不同优化器Loss对比曲线之三，收敛稳定性差异明显](../figures/cases/ascend_gan_mixed_precision_loss_nan_localization/shape_cast_optimizer_compare_3.png)

通过上述实验发现，使用 `NPUFusedAdam` 优化器并正确配置混合精度参数后，模型的收敛效果显著改善，Loss 曲线更加稳定。

## 问题根因总结

经过深入排查与实验验证，导致 GAN 模型在 NPU 混合精度训练中出现 Loss 异常及收敛问题的主要根因如下：

1. **混合精度配置缺失关键参数**：在调用 `amp.initialize` 进行混合精度初始化时，未正确添加 `combine_grad=True` 参数。该参数对于在多卡或复杂算子场景下正确合并梯度至关重要，缺失会导致梯度计算错误，进而引发 NaN 或 Loss 发散。
2. **优化器实例冗余与冲突**：在代码重构过程中，定义了新的 VGG Loss 优化器，但未清理旧的优化器实例。这导致同一模型参数被多个优化器同时更新，且未配合正确的梯度合并策略，造成梯度更新混乱，表现为 Loss 双向增大或异常波动。

## 解决方案建议

针对类似 GAN 模型在 NPU 上的混合精度训练问题，建议采取以下措施：

1. **规范混合精度初始化**：确保在 `amp.initialize` 中显式指定 `combine_grad=True`，以保证梯度合并的正确性。
2. **清理冗余优化器**：在修改模型 Loss 函数或结构时，务必检查并删除不再使用的优化器实例，避免参数更新冲突。
3. **选用专用优化器**：优先使用 NPU 优化的 `NPUFusedAdam` 等专用优化器，以提升训练稳定性和收敛速度。
4. **关注算子 Shape 敏感性**：对于特定 Shape 的算子（如 Conv2d），若出现数值不稳定，可尝试通过 Cast 操作调整其精度，或结合优化器策略进行微调。

