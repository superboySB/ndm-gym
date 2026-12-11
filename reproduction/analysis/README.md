# 已有结果的 CPU 复核与重建

从本仓库根目录运行：

```bash
reproduction/run.sh build
NDM_GPU=none reproduction/run.sh python reproduction/analysis/evidence.py all
NDM_GPU=none reproduction/run.sh python -m pytest reproduction/analysis/test_evidence.py -q -p no:cacheprovider
```

`all` 只做解包、SHA-256 核验、CPU checkpoint 读取、数值汇总和绘图，绝不启动训练或仿真评估。单独操作可用 `unpack`、`verify`、`rebuild`；`--no-plots` 跳过绘图。默认 `verify` 检查 checkpoint 的 iteration、保存参数、模型输入输出尺寸和最终 optimizer 状态；显式 `--hash-only` 会跳过反序列化，并在 `verification.json` 如实标注。

`artifacts/manifest.json` 记录 10 个压缩包及 554 个原始文件的哈希、18 个已转换飞行 NPZ 和 provenance 的哈希，以及固定上游版本的 25 个源码/官网表哈希。原始元数据、checkpoint、日志、评估 JSON/NPZ、旧报告图表、原始协议和实际运行的封装脚本均保留原 bytes。压缩包展开到忽略 Git 的 `reproduction/evidence/`，成员路径全部相对；任何已有文件若哈希不符，脚本拒绝覆盖。

旧运行目录和旧镜像名称只在不可变归档内作为历史来源保留。正常执行从本仓库源码、`reproduction/data/drone_racing/` 和归档读取；路径解析只用稳定的证据类别与 flight 文件名，不访问原宿主目录。checkpoint 不重新序列化，因此原 SHA-256 保持不变。重新评估归档 checkpoint 时显式传 `--data_dir reproduction/data/drone_racing`；逐项命令见 [commands.json](../protocols/commands.json)。这些命令是复跑参考，本次迁移没有执行。

重建输出为五份结果报告、`summary.json`、`verification.json` 和样本效率 SVG/PNG。图表的输入与输出哈希、绘图库版本另存 `plot_provenance.json`。原始图表仍在不可变证据归档里。官方只保存 nominal 单条轨迹；因此可以独立重算其全帧 RMSE，但无法从保存物恢复全部 256 条扰动轨迹的误差，只能核验官方指标原件及哈希。

原实验范围：fast 六次完成及一次迭代前容器启动失败；accurate 原六项计划中两次完成、一次用户中断、三次未启动即取消；fast seed0 的 60 个事后评估点；两个 fast seed0 的开环预测与步进吞吐诊断。它们比较完整命名配置，不是仅控制 critic、WM 参数化或 WM 有无的严格消融。
