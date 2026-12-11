# 官方 fast：六次既有训练

原版模型、算法、任务与命名配置，最后 checkpoint；评估 seed0、256 扰动起点、完整17.34秒 ellipse。

| config | seed | 迭代 | 外部训练 s | trainer s | 成功均值 mm | 成功率 | nominal RMSE mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| quadrotor-supertrack-fast | 0 | 1500 | 85.922 | 81.341 | 5.5245 | 100.0% | 3.2887 |
| quadrotor-supermimic-fast | 0 | 1500 | 130.869 | 126.297 | 10.0047 | 100.0% | 8.8931 |
| quadrotor-supertrack-fast | 1 | 1500 | 50.092 | 45.734 | 5.9769 | 100.0% | 3.7119 |
| quadrotor-supermimic-fast | 1 | 1500 | 96.542 | 92.311 | 11.5750 | 100.0% | 9.1183 |
| quadrotor-supertrack-fast | 2 | 1500 | 50.303 | 45.895 | 6.3063 | 100.0% | 4.2081 |
| quadrotor-supermimic-fast | 2 | 1500 | 96.359 | 92.036 | 8.5366 | 100.0% | 5.8431 |

| 配置，3 seeds | 外部训练 s，均值±样本SD | trainer s | 位置 mm |
|---|---:|---:|---:|
| quadrotor-supermimic-fast | 107.924 ± 19.872 | 103.548 ± 19.702 | 10.039 ± 1.519 |
| quadrotor-supertrack-fast | 62.106 ± 20.626 | 57.657 ± 20.511 | 5.936 ± 0.392 |

SuperTrack seed0 首次容器用户名解析失败发生在第1次迭代前，耗时3.189秒；失败日志完整保留，修复USER/LOGNAME后使用seed0-r1。失败未当作额外训练seed或算法失败。

位置是成功完成的扰动飞行的平均欧氏误差，不是 RMSE；成功率以全部起点为分母。nominal RMSE 独立计算于无扰动单轨迹全部帧。
训练墙钟含编译，trainer wall 与外部子进程计时起点不同；缓存状态已原样归档。设备 RTX 4070 Ti SUPER，不能用跨硬件耗时比宣称算法加速。

所有表由本仓库原始归档重新生成：[机器数据](summary.json) · [哈希及 checkpoint 核验](verification.json)。
