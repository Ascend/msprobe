"""msprobe Megatron NaN 监控——独立包（训练侧采集与本地上报）。

子模块：megatron_nan（适配层）、nan_async（异步回收管线）、
state（区间配对与首次快照）、output（JSONL 滚动 / .prom 原子发布）。
本包不依赖 msprobe.pytorch.monitor / msprobe.core 的任何其他子模块。
"""
