<h1 align="center">MindStudio Probe</h1>

<div align="center">
<p><b><span style="font-size:24px;">昇腾 AI 全场景精度调试利器</span></b></p>

[![快速入门](https://badgen.net/badge/快速入门/QuickStart/blue)](./zh/quick_start/pytorch_quick_start.md)
[![精确搜索](https://badgen.net/badge/精确搜索/ReadTheDocs/blue)](https://msprobe.readthedocs.io/zh-cn/latest/)
[![AI问答(DeepWiki)](https://badgen.net/badge/AI问答/DeepWiki/blue)](https://deepwiki.com/mindstudio-docs/master)
[![AI问答(ZRead)](https://badgen.net/badge/AI问答/ZRead/blue)](https://zread.ai/mindstudio-docs/master)
[![AI Skill](https://badgen.net/badge/AI%20Skill/msAgent/purple)](https://gitcode.com/Ascend/msagent/blob/master/docs/zh/agent_guide/accuracy.md)
[![昇腾社区](https://badgen.net/badge/昇腾社区/Community/blue)](https://www.hiascend.com/)
[![报告问题](https://badgen.net/badge/报告问题/Issues/blue)](https://gitcode.com/Ascend/msprobe/issues)

</div>

## ✨ 最新消息

<span style="font-size:14px;">

🔹 **[2026.12.19]**：[MindStudio Probe 26.3.0 正式发布](https://gitcode.com/Ascend/msprobe/releases/tag_MindStudio_26.3.0.B090_001)：新增 vLLM KV Cache 采集与校验、自定义标签采集与比对能力，并增强整网 NaN 检测、ACLGraph 自定义 API 采集与数据采集稳定性<br>
🔹 **[2026.10.16]**：[MindStudio Probe 26.2.0 正式发布](https://gitcode.com/Ascend/msprobe/releases/tag_MindStudio_26.2.0.B110_001)：强化 Slime/VeRL 训推一致性分析，新增模块输入 Tensor 覆盖加载、自定义精度比对算法和 ACLGraph 整网采集能力<br>
🔹 **[2026.07.27]**：[MindStudio Probe 26.1.0 正式发布](https://gitcode.com/Ascend/msprobe/releases/tag_MindStudio_26.1.0.B100_002)：新增整网 NaN 检测、PyTorch Inductor 自动精度比对、服务化推理异常感知，并增强自定义算子采集与 VeRL 超参校验能力<br>
🔹 **[2026.04.29]**：[MindStudio Probe 26.0.0 正式发布](https://gitcode.com/Ascend/msprobe/releases/tag_MindStudio_26.0.0.B120_0012)：新增 VeRL 训推一致性比对、vLLM/SGLang 推理精度数据采集、vLLM 动态启停 dump 及随机行为检查与固定能力<br>
🔹 **[2026.03.28]**：[msprobe 仓库 ADump 模块日落下线通知](https://gitcode.com/Ascend/msprobe/discussions/2)<br>
🔹 **[2026.03.20]**：上线[大模型训练精度定位指南](./zh/best_practices/train_debug_guide.md)、[大模型推理精度定位指南](./zh/best_practices/infer_debug_guide.md)及[常用框架工具使能指南](./zh/best_practices/dump_enable_guide.md)<br>
🔹 **[2025.12.31]**：MindStudio Probe 精度调试工具全面开源

</span>

## ℹ️ 简介

MindStudio Probe（MindStudio 精度调试工具，msProbe）是针对昇腾 AI 处理器打造的全场景精度调试工具链，专为模型开发的精度调试环节设计，支持 PyTorch、MindSpore 等主流框架，可显著提升用户定位模型精度问题的效率。

## ⚙️ 功能介绍

msProbe 围绕模型精度调试提供三大核心能力，覆盖「数据采集 → 精度比对 → 可视化」完整流程：

| 核心功能 | 功能说明 | 快速入口 |
|---|---|---|
| 数据采集 | 通过 config.json 配置，一键采集模型训练/推理过程中的精度数据 | [PyTorch 数据采集](./zh/user_guide/dump/pytorch_data_dump_instruct.md) |
| 精度比对 | 将采集到的精度数据进行比对，定位出现精度差异的网络层/算子 | [PyTorch 精度比对](./zh/user_guide/accuracy_compare/pytorch_accuracy_compare_instruct.md) |
| 可视化 | 解析 dump 数据还原模型图结构，分级可视化定位精度差异 | [分级可视化构图比对](./zh/user_guide/accuracy_compare/pytorch_visualization_instruct.md) |

> 上表为最常用的 PyTorch 场景入口。更多框架及使用场景请参见《[msProbe 使用指南](./zh/user_guide/README.md)》。

## 🚀 快速入门

10 分钟快速一站式体验数据采集、NPU/GPU 精度比对与分级可视化构图比对的完整流程，请参见《[msProbe 快速入门](./zh/quick_start/pytorch_quick_start.md)》。

## 🧩 AI Skill 指南

精度数据采集、精度比对与分析等高频操作，可通过 [msAgent](https://gitcode.com/Ascend/msagent/tree/master) 的精度调试 skill 以对话方式自动完成，无需手工配置与逐层排查。完整能力与示例提示词参见《[Accuracy 精度调试](https://gitcode.com/Ascend/msagent/blob/master/docs/zh/agent_guide/accuracy.md)》。

## 📦 安装指南

支持 PyPI 安装、WHL 安装、源码编译三种方式，具体请参见《[msProbe 安装指南](./zh/install_guide/msprobe_install_guide.md)》。

## 📘 使用指南

工具的详细使用方法，请参见《[msProbe 使用指南](./zh/user_guide/README.md)》。

## 💡 典型案例

通过典型问题场景帮助用户理解并掌握工具使用，请参见《[msProbe 典型案例](./zh/best_practices/README.md)》。

## ❓ FAQ

常见问题及解决方案汇总，请参见《[FAQ](./zh/support/faq.md)》。

## 🌌 智能检索

为提升文档查阅效率，我们提供多种高效检索方式：<br>
🔹 [精确搜索（ReadTheDocs）](https://msprobe.readthedocs.io/zh-cn/latest/)：关键词全文检索，直达接口、参数与报错等信息。<br>
🔹 [AI 问答（DeepWiki）](https://deepwiki.com/mindstudio-docs/master)：自然语言问答，快速把握项目架构与模块关系。<br>
🔹 [AI 问答（ZRead）](https://zread.ai/mindstudio-docs/master)：中文问答体验更优，精准定位功能用法与细节。

## 🛠️ 贡献指南

欢迎参与项目贡献，请参见《[贡献指南](./zh/contributing/contributing_guide.md)》。

## ⚖️ 相关说明

🔹 《[版本说明](https://gitcode.com/Ascend/msprobe/releases)》<br>
🔹 《[开发者指南](./zh/development_guide/develop_guide.md)》<br>
🔹 《[安全声明](./zh/legal/SECURITY.md)》<br>
🔹 《[免责声明](./zh/legal/disclaimer.md)》<br>
🔹 《[许可证声明](./zh/legal/license_notice.md)》

## 🤝 建议与交流

欢迎大家为社区做贡献。如果有任何疑问或建议，请提交 [Issues](https://gitcode.com/Ascend/msprobe/issues)，我们会尽快回复。感谢您的支持。

🔹 [msProbe SIG 会议](https://meeting.ascend.osinfra.cn/?sig=sig-sig-mstt)：定期社区例会，欢迎参与交流与讨论。

| 即时互动（微信群） | 官方资讯（公众号） | 深度支持（助手/论坛） |
|:---:|:---:|:---|
| <img src="https://raw.gitcode.com/Ascend/docs/files/master/common/Writing_Template/figures/qr_code_wechat_work.png" width="120"><br><sub>*扫码加入技术交流群*</sub> | <img src="https://raw.gitcode.com/Ascend/docs/files/master/common/Writing_Template/figures/qr_code_wechat_official_account.png" width="120"><br><sub>*扫码关注官方公众号*</sub> | 扫码入群并关注公众号，直达 MindStudio 用户与开发者最快捷的交流平台：<br> **快速提问：** 与社区小伙伴即时探讨技术问题<br>**掌握动态：** 第一时间获取版本发布与功能更新通知<br> **经验共享：** 与广大开发者交流最佳实践与实战心得  <br> <br> **更多支持渠道**：👉 昇腾助手：[![WeChat](https://img.shields.io/badge/WeChat-07C160?style=flat-square&logo=wechat&logoColor=white)](https://gitcode.com/Ascend/msit/blob/master/docs/zh/figures/readme/xiaozhushou.png) 👉 昇腾论坛：[![Website](https://img.shields.io/badge/Website-%231e37ff?style=flat-square&logo=RSS&logoColor=white)](https://www.hiascend.com/forum/) |

## 🙏 致谢

本工具由华为技术有限公司与开发者联合贡献。

感谢来自社区的每一个PR，欢迎贡献！

```{toctree}
:maxdepth: 2
:caption: 使用指南
:hidden:
msProbe 使用指南 <zh/user_guide/README>
```

```{toctree}
:maxdepth: 2
:caption: 开始使用
:hidden:
安装指南 <zh/install_guide/msprobe_install_guide>
快速入门 <zh/quick_start/pytorch_quick_start>
PyTorch 最小快速入门 <zh/quick_start/pytorch_minimal_quick_start>
常见问题 <zh/support/faq>
安全声明 <zh/legal/SECURITY>
```

```{toctree}
:maxdepth: 2
:caption: 功能指南-训练场景
:hidden:

训练前配置检查 <zh/user_guide/config_check_instruct>
数据采集 <zh/user_guide/dump/pytorch_data_dump_instruct>
分级可视化构图比对 <zh/user_guide/accuracy_compare/pytorch_visualization_instruct>
精度比对 <zh/user_guide/accuracy_compare/pytorch_accuracy_compare_instruct>
编译精度比对 <zh/user_guide/accuracy_compare/pytorch_compile_accuracy_compare_instruct>
训练状态监测 <zh/user_guide/monitor_instruct>
趋势可视化 <zh/user_guide/accuracy_compare/trend_visualization_instruct>
精度预检 <zh/user_guide/accuracy_checker/pytorch_accuracy_checker_instruct>
```

```{toctree}
:maxdepth: 2
:caption: 功能指南-推理场景
:hidden:

# vLLM推理
vLLM 数据采集（Eager/图模式） <zh/user_guide/dump/vllm_dump_instruct>
vLLM torchair数据采集 <zh/user_guide/dump/torchair_dump_instruct>

# SGLang推理
SGLang eager模式数据采集 <zh/user_guide/dump/sglang_eager_dump_instruct>

# ATB推理
ATB数据采集 <zh/user_guide/dump/atb_data_dump_instruct>
ATB精度比对 <zh/user_guide/accuracy_compare/atb_data_compare_instruct>
ATB和离线模型数据转换 <zh/user_guide/dump/data_parse_instruct>

# 离线模型推理
离线模型数据采集 <zh/user_guide/dump/infer_offline_dump_instruct>
离线模型比对 <zh/user_guide/accuracy_compare/infer_compare_offline_model_instruct>
离线模型数据比对 <zh/user_guide/accuracy_compare/offline_data_compare_instruct>
```

```{toctree}
:maxdepth: 2
:caption: 定位指南
:hidden:

大模型训练精度定位指南 <zh/best_practices/train_debug_guide>
大模型推理精度定位指南 <zh/best_practices/infer_debug_guide>
常见框架dump工具使能 <zh/best_practices/dump_enable_guide>
```
