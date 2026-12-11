# 与固定版本官网 ellipse 结果对照

本机只复现每方法seed0；官网为seeds0–2均值±样本SD。两者均为6000迭代accurate、最后checkpoint、256起点、评估seed0。

| 方法 | 官网位置 mm | 本机 seed0 mm | 本机成功率 | 官网 trainer min | 本机 trainer min |
|---|---:|---:|---:|---:|---:|
| supertrack | 3.06 ± 0.01 | 3.0544 | 100.0% | 13.2 ± 0.0 | 10.429 |
| supermimic | 5.71 ± 0.15 | 5.5908 | 100.0% | 17.6 ± 0.0 | 17.862 |

单seed跟踪误差复现到官网数值量级，尚不能证明官网三seed稳定性或全部任务复现。官网A100 40GB SXM4，本机RTX4070TiSUPER；官网训练中评估，本机评估后置，不直接比较时间排名。

[固定版本官网表](https://github.com/Frank-ZY-Dou/ndm-gym/blob/f74be5a8284c10dde2dbdd206acd974456430d71/benchmarks/quadrotor_racing_tracking/results.md) · [可审计摘录](../protocols/published_reference.json) · [样本效率](sample_efficiency.md)
