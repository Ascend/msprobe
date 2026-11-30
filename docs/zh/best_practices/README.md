# msProbe典型案例

本文档介绍精度调试的典型场景与对应案例，涵盖基础案例以及训练、推理两大类场景，并按问题根因分类。

下列案例以基础案例和训练、推理两大场景分类，其中训练、推理场景下以问题根因分类。

**基础案例**

- [大模型训练精度定位指南](./train_debug_guide.md)
- [大模型推理精度定位指南](./infer_debug_guide.md)
- [常见框架dump工具使能](./dump_enable_guide.md)

**训练**

- AI框架
  - [基于昇腾的MOVA模型NaN问题定位分析](./ascend_mova_model_nan_analysis.md)
  - [基于昇腾的SparseTrack模型梯度溢出定位与显式精度提升方案](./ascend_sparsetrack_gradient_overflow_localization.md)
  - [MindSpeed-RL 重复训练 Loss 不一致：定位 HCCL 确定性配置失效并修复](./ascend_mindspeed_rl_loss_inconsistency_hccl_determinism.md)
  - [昇腾确定性计算失效：Buffer Size配置冲突定位与解决](./ascend_determinism_buffer_size_config_conflict.md)
- CANN算子
  - [基于昇腾的80卡大模型训练确定性排查](./ascend_80_card_large_model_training_determinism_troubleshooting.md)
  - [基于昇腾的多模态理解训练NaN问题定位](./ascend_multimodal_training_nan_analysis.md)
  - [基于昇腾的DIT模型inverse算子反向缺失定位与修复实践](./ascend_dit_inverse_backward_missing_localization.md)
  - [基于昇腾的DINOv模型训练非确定性计算定位与解决实践](./ascend_dinov_training_determinism_troubleshooting.md)
- 模型代码
  - [基于昇腾的Qwen2.5-omni模型确定性排查](./ascend_qwen25_omni_determinism_troubleshooting.md)
  - [昇腾NPU大模型训练bigop反向累加序不一致精度不对齐的定位与解决](./ascend_bigop_backward_accumulation_order_misalignment.md)
  - [基于昇腾的大模型预训练 grad_norm 异常：torch.empty 初始化问题定位与修复](./ascend_pretrain_gradnorm_torch_empty_init_fix.md)
  - [SDXL模型迁移昇腾NPU训练Loss为NaN：Flash Attention Scale参数对齐实践](./ascend_sdxl_training_nan_flash_attention_scale_alignment.md)
  - [基于CANN的昇腾NPU混合精度训练GAN模型Loss为NaN定位与优化实践](./ascend_gan_mixed_precision_loss_nan_localization.md)
  - [基于昇腾的 Qwen3-VL-235B Loss 对不齐问题定位与解决实践](./ascend_qwen3_vl_235b_loss_diff_localization.md)
  - [昇腾 NPU 上多模态大模型梯度范数尖刺：定位思路与优化方案](./ascend_multimodal_gradnorm_spike_localization.md)
- 训练数据
  - [基于昇腾的Gemma模型重复训练Loss差异定位](./ascend_gemma_retrain_loss_diff_analysis.md)
  - [基于昇腾的mmdetection训练NaN问题定位](./ascend_mmdetection_training_nan_localization.md)
- 引擎&加速库
  - [基于昇腾的复杂dump数据分析GradNorm NaN定位实践](./ascend_complex_dump_gradnorm_nan_analysis.md)
  - [基于昇腾的Kimi2.5训推一致性优化](./ascend_kimi2_5_train_infer_consistency_optimization.md)
  - [基于昇腾的GLM5适配与训推一致性优化](./ascend_glm5_adaptation_training_Inference_consistency_optimization.md)
  - [昇腾平台DeepSeek-R1 671B训练gnorm异常定位与修复实践](./ascend_deepseek_r1_671b_training_gnorm_anomaly_fix.md)
  - [强化学习训推一致性排查](./ascend_rl_train_infer_consistency_alignment.md)
  - [昇腾 NPU 上 Qwen2.5 全参微调精度对齐：从数据预处理到 Pack 模式优化](./ascend_qwen2_5_sft_precision_alignment.md)
  - [昇腾 Mindspeed-RL 强化学习训练 grad_norm NaN：定位思路与防护方案](./ascend_mindspeed_rl_gradnorm_nan_localization.md)
- 非昇腾软件栈问题
  - [基于昇腾的Qwen2.5-omni框架迁移Loss差异定位](./ascend_qwen2_5_omni_loss_diff_localization.md)

**推理**

- AI框架
  - [昇腾NPU上PyTorch图模式推理多Batch与单Batch不一致的定位与解决](./ascend_pytorch_graph_mode_multi_batch_inconsistency.md)
  - [昇腾 NPU 上 vLLM-Omni Qwen-Image-Edit 出图异常：定位与解决实践](./ascend_vllm_omni_qwen_image_edit_output_anomaly.md)
  - [DeepSeek-R1 MLA 算子精度问题定位（昇腾 NPU）](./ascend_deepseek_r1_mla_op_precision_localization.md)
  - [DeepSeek-V4 在昇腾 vLLM-Ascend 的精度问题定位与解决实践](./ascend_deepseek_v4_vllm_ascend_precision_localization.md)
- CANN算子
  - [CANN版本升级后的推理请求回复乱码问题](./problem_of_garbled_response_after_cann_upgrade.md)
  - [DeepSeek模型AIME精度问题定位思路与优化实践](./ascend_deepseek_aime_accuracy_localization.md)
  - [昇腾跨平台OM推理精度异常定位与解决实践](./ascend_cross_platform_om_inference_precision_anomaly.md)
  - [图像生成模型迁移昇腾 NPU 后推理噪声重：baddbmm 溢出定位与动态精度提升修复](./ascend_image_gen_model_baddbmm_overflow_fix.md)
- 模型代码
  - [基于昇腾的tora模型推理差异定位](./ascend_tora_inference_diff_localization.md)
  - [基于昇腾的Qwen-Image-Edit模型TP8花图问题定位](./ascend_qwen_image_edit_tp8_distorted_image_localization.md)
- 引擎&加速库
  - [基于昇腾的VL模型迁移vLLM精度问题](./ascend_vl_migration_vllm_precision.md)
  - [基于昇腾的DeepSeek-V4 GPQA精度优化](./ascend_deepseek_v4_gpqa_accuracy_optimization.md)
  - [Qwen2.5模型推理回复复读问题](./inference_reply_replay_problem_of_Qwen2.5.md)
  - [基于昇腾的Qwen3-Embedding输出不一致：Prefix Caching特性定位与解决](./ascend_qwen3_embedding_prefix_caching_inconsistency.md)
  - [vLLM-Ascend PD 分离多并发 Prompt 污染根因分析与修复实践](./ascend_vllm_pd_prompt_contamination_fix.md)
  - [昇腾 NPU 上 vLLM-Ascend 0.20.2rc1 部署 GLM-5.1 精度异常定位与解决实践](./ascend_glm5_1_vllm_ascend_precision_anomaly.md)
- 量化
  - [昇腾vLLM-Ascend PD分离精度异常：根因定位与修复方案](./ascend_vllm_pd_disaggregation_precision_anomaly.md)
