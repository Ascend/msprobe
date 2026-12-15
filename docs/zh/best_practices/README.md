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
  - [MindSpeed-RL重复训练Loss不一致：定位HCCL确定性配置失效并修复](./ascend_mindspeed_rl_loss_inconsistency_hccl_determinism.md)
  - [昇腾确定性计算失效：Buffer Size配置冲突定位与解决](./ascend_determinism_buffer_size_config_conflict.md)
  - [昇腾NPU训练matmul反向报错Expected a proper Tensor but got None的定位与两种解法](./ascend_matmul_backward_none_tensor_error.md)
  - [静态图训练梯度溢出（Grad Norm Inf）问题排查与优化指南](./ascend_static_graph_gradnorm_inf_troubleshooting.md)
- CANN算子
  - [基于昇腾的80卡大模型训练确定性排查](./ascend_80_card_large_model_training_determinism_troubleshooting.md)
  - [基于昇腾的多模态理解训练NaN问题定位](./ascend_multimodal_training_nan_analysis.md)
  - [基于昇腾的DiT模型inverse算子反向缺失定位与修复实践](./ascend_dit_inverse_backward_missing_localization.md)
  - [基于昇腾的DINOv模型训练非确定性计算定位与解决实践](./ascend_dinov_training_determinism_troubleshooting.md)
  - [同代码同数据集下Loss差异：基于昇腾CANN的定位与解决实践](./ascend_same_code_loss_diff_cann_localization.md)
- 模型代码
  - [基于昇腾的Qwen2.5-Omni模型确定性排查](./ascend_qwen25_omni_determinism_troubleshooting.md)
  - [昇腾NPU大模型训练bigop反向累加序不一致精度不对齐的定位与解决](./ascend_bigop_backward_accumulation_order_misalignment.md)
  - [基于昇腾的大模型预训练grad_norm异常：torch.empty初始化问题定位与修复](./ascend_pretrain_gradnorm_torch_empty_init_fix.md)
  - [SDXL模型迁移昇腾NPU训练Loss为NaN：Flash Attention Scale参数对齐实践](./ascend_sdxl_training_nan_flash_attention_scale_alignment.md)
  - [基于CANN的昇腾NPU混合精度训练GAN模型Loss为NaN定位与优化实践](./ascend_gan_mixed_precision_loss_nan_localization.md)
  - [基于昇腾的Qwen3-VL-235BLoss对不齐问题定位与解决实践](./ascend_qwen3_vl_235b_loss_diff_localization.md)
  - [昇腾NPU上多模态大模型梯度范数尖刺：定位思路与优化方案](./ascend_multimodal_gradnorm_spike_localization.md)
  - [基于昇腾的llama3单机精度不对齐：定位思路与规避方案](./ascend_llama3_single_node_precision_misalignment.md)
  - [昇腾环境下MindSpeed-LLM与LLaMA-Factory loss对不齐问题定位与解决方案](./ascend_mindspeed_llm_llamafactory_loss_diff_localization.md)
  - [Qwen2.5-VL-7B模型在昇腾NPU平台的训练精度对齐问题定位与解决实践](./ascend_qwen2_5_vl_7b_training_precision_alignment.md)
  - [InternLM2在昇腾NPU上LLaMAFactory与MindSpeed-LLM精度对齐实践](./ascend_internlm2_llamafactory_mindspeed_alignment.md)
  - [昇腾MindSpeed-MM多模态模型迁移中的超参一致性对齐实践](./ascend_mindspeed_mm_hyperparameter_alignment.md)
- 训练数据
  - [基于昇腾的Gemma模型重复训练Loss差异定位](./ascend_gemma_retrain_loss_diff_analysis.md)
  - [基于昇腾的MMDetection训练NaN问题定位](./ascend_mmdetection_training_nan_localization.md)
  - [昇腾NPU上qwen3vl多模态训练首步loss不对齐定位与解决方案](./ascend_qwen3vl_first_step_loss_diff_localization.md)
  - [SparseDrive在昇腾NPU上的精度差异排查与解决方案](./ascend_sparsedrive_precision_diff_troubleshooting.md)
  - [基于MindSpeed-MM的多模态训练梯度NaN问题定位与修复实践（昇腾NPU）](./ascend_mindspeed_mm_training_grad_nan_fix.md)
- 引擎&加速库
  - [基于昇腾的复杂dump数据分析GradNorm NaN定位实践](./ascend_complex_dump_gradnorm_nan_analysis.md)
  - [基于昇腾的Kimi2.5训推一致性优化](./ascend_kimi2_5_train_infer_consistency_optimization.md)
  - [基于昇腾的GLM-5适配与训推一致性优化](./ascend_glm5_adaptation_training_Inference_consistency_optimization.md)
  - [昇腾平台DeepSeek-R1 671B训练grad_norm异常定位与修复实践](./ascend_deepseek_r1_671b_training_gnorm_anomaly_fix.md)
  - [强化学习训推一致性排查](./ascend_rl_train_infer_consistency_alignment.md)
  - [昇腾NPU上Qwen2.5全参微调精度对齐：从数据预处理到Pack模式优化](./ascend_qwen2_5_sft_precision_alignment.md)
  - [昇腾MindSpeed-RL强化学习训练grad_norm NaN：定位思路与防护方案](./ascend_mindspeed_rl_gradnorm_nan_localization.md)
  - [基于昇腾NPU的Wemm2模型精度对齐问题定位与解决实践](./ascend_wemm2_model_precision_alignment.md)
  - [昇腾NPU上LoRA微调Loss出现NaN的排查与解决方案](./ascend_lora_finetune_loss_nan_troubleshooting.md)
- 非昇腾软件栈问题
  - [基于昇腾的Qwen2.5-omni框架迁移Loss差异定位](./ascend_qwen2_5_omni_loss_diff_localization.md)

**推理**

- AI框架
  - [昇腾NPU上PyTorch图模式推理多Batch与单Batch不一致的定位与解决](./ascend_pytorch_graph_mode_multi_batch_inconsistency.md)
  - [昇腾NPU上vLLM-Omni Qwen-Image-Edit出图异常：定位与解决实践](./ascend_vllm_omni_qwen_image_edit_output_anomaly.md)
  - [DeepSeek-R1 MLA算子精度问题定位（昇腾NPU）](./ascend_deepseek_r1_mla_op_precision_localization.md)
  - [DeepSeek-V4在昇腾vLLM-Ascend的精度问题定位与解决实践](./ascend_deepseek_v4_vllm_ascend_precision_localization.md)
  - [MindIE大模型推理精度异常定位实战指南](./ascend_mindie_inference_precision_anomaly_guide.md)
  - [昇腾NPU上图像配准小模型精度对齐问题排查与优化实践](./ascend_image_registration_model_precision_alignment.md)
- CANN算子
  - [CANN版本升级后的推理请求回复乱码问题](./problem_of_garbled_response_after_cann_upgrade.md)
  - [DeepSeek模型AIME精度问题定位思路与优化实践](./ascend_deepseek_aime_accuracy_localization.md)
  - [昇腾跨平台OM推理精度异常定位与解决实践](./ascend_cross_platform_om_inference_precision_anomaly.md)
  - [图像生成模型迁移昇腾NPU后推理噪声重：baddbmm溢出定位与动态精度提升修复](./ascend_image_gen_model_baddbmm_overflow_fix.md)
  - [Atlas 800I A3上W8A8量化模型推理输出乱码定位与解决](./ascend_w8a8_quant_garbled_output_localization.md)
- 模型代码
  - [基于昇腾的tora模型推理差异定位](./ascend_tora_inference_diff_localization.md)
  - [基于昇腾的Qwen-Image-Edit模型TP8花图问题定位](./ascend_qwen_image_edit_tp8_distorted_image_localization.md)
- 引擎&加速库
  - [基于昇腾的VL模型迁移vLLM精度问题](./ascend_vl_migration_vllm_precision.md)
  - [基于昇腾的DeepSeek-V4 GPQA精度优化](./ascend_deepseek_v4_gpqa_accuracy_optimization.md)
  - [Qwen2.5模型推理回复复读问题](./inference_reply_replay_problem_of_Qwen2.5.md)
  - [基于昇腾的Qwen3-Embedding输出不一致：Prefix Caching特性定位与解决](./ascend_qwen3_embedding_prefix_caching_inconsistency.md)
  - [vLLM-Ascend PD分离多并发Prompt污染根因分析与修复实践](./ascend_vllm_pd_prompt_contamination_fix.md)
  - [GLM-5.1模型在昇腾NPU图模式下的推理输出乱码问题排查与解决方案](./ascend_glm5_1_graph_mode_garbled_output_fix.md)
- 量化
  - [昇腾vLLM-Ascend PD分离精度异常：根因定位与修复方案](./ascend_vllm_pd_disaggregation_precision_anomaly.md)
