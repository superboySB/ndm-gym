# 官方 accurate：两次完成与取消范围

原版模型、算法、任务与命名配置，最后 checkpoint；评估 seed0、256 扰动起点、完整17.34秒 ellipse。

| config | seed | 迭代 | 外部训练 s | trainer s | 成功均值 mm | 成功率 | nominal RMSE mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| quadrotor-supertrack-accurate | 0 | 6000 | 630.324 | 625.713 | 3.0544 | 100.0% | 1.1156 |
| quadrotor-supermimic-accurate | 0 | 6000 | 1076.210 | 1071.719 | 5.5908 | 100.0% | 3.7194 |

原先6项计划保留为2完成、1中断、3未启动即取消。ST seed1日志到5350，最后实际保存checkpoint4000；不进入最终性能均值。每方法只有seed0，不计算跨seed SD。

位置是成功完成的扰动飞行的平均欧氏误差，不是 RMSE；成功率以全部起点为分母。nominal RMSE 独立计算于无扰动单轨迹全部帧。
训练墙钟含编译，trainer wall 与外部子进程计时起点不同；缓存状态已原样归档。设备 RTX 4070 Ti SUPER，不能用跨硬件耗时比宣称算法加速。

所有表由本仓库原始归档重新生成：[机器数据](summary.json) · [哈希及 checkpoint 核验](verification.json)。
