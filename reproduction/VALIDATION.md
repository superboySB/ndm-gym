# 迁移验收记录（2026-12-11）

本次只迁移既有实验、构建独立 Docker、执行 CPU 核验和重绘图表；**新增训练 0 次，新增 GPU 评估/吞吐测量 0 次**。历史结果不冒充在新镜像中重新测量的结果。

## 独立环境

- 分支：`reimplementation`。训练、环境、模型、数据处理及测试源码保持上游 `f74be5a8284c10dde2dbdd206acd974456430d71` 原样。
- 从公开、固定 digest 的 Python 3.12.16 slim 镜像构建；宿主机没有安装 Python 包。46 个训练依赖与历史冻结清单一致，另加 9 个 CPU 绘图依赖。
- 本次构建的 `ndm-gym:reimplementation` 镜像 ID 为 `sha256:78e1015e52e2ece49bc2ec48e2efdcf4ace241f11b59d229f3fba24d85601076`。公开重建环境与原实验包版本对齐，不声称 OS/镜像逐字节等同。
- 只挂载本仓库；源码只读，数据、展开证据和输出可写。正常入口没有外部项目的 source、软链接或导入路径依赖。
- 完整依赖、构建文件 SHA、CPU 测试和 dry-run 记录见 [runtime_manifest.json](runtime_manifest.json)。

## 实际通过的检查

| 检查 | 结果 |
|---|---|
| `pip check` | 无损坏依赖 |
| `run.sh verify` | 22 个保护源码文件与固定 Git blob 完全一致 |
| 原版四旋翼 CPU 测试 | 21 passed、3 GPU skipped、54 deselected |
| 四种命名配置 dry-run | 全部解析成功，相对原版参数差异均为空；未启动训练 |
| 迁移运行器与证据分析测试 | 8 passed（运行器 4、证据分析 4） |
| 从压缩包独立恢复证据 | 临时移走原展开目录后，仅从 10 个归档恢复 554 文件并通过核验；临时目录已删除 |
| 新镜像中的完整离线核验 | 25 个源码/官网文件、10 个归档、554 个成员、18 个 NPZ、8 个完整 run、60 个曲线点通过 |
| Checkpoint CPU 核验 | 参数、迭代、权重结构、normalizer、Muon/EMA、时钟和 SHA 一致；nominal NPZ 全帧 RMSE 独立重算通过 |
| 不完整实验保留 | 启动失败 1；accurate 完成 2、中断 1、未启动即取消 3，未混入完成均值 |
| 图表 | 样本效率和官方无人机速度图均由已有数字重建，PNG/SVG 已目视检查；CSV/JSON/绘图脚本保留 |
| 文档及 Git 范围 | 本地链接有效；18 个 NPZ 纳入 Git，展开证据/新输出/缓存忽略；没有提交临时展开副本 |

验收用命令如下，全部从仓库根目录执行：

```bash
reproduction/run.sh build
NDM_GPU=none reproduction/run.sh verify
NDM_GPU=none reproduction/run.sh python -m pip check
NDM_GPU=none reproduction/run.sh test
NDM_GPU=none reproduction/run.sh python -m pytest -q -p no:cacheprovider \
  reproduction/test_runtime.py reproduction/analysis/test_evidence.py \
  --basetemp /tmp/ndm-portable-tests
NDM_GPU=none reproduction/run.sh python reproduction/analysis/evidence.py all
NDM_GPU=none reproduction/run.sh python reproduction/analysis/plot_quadrotor_speedups.py
# 依次替换四种 --config；dry-run 不创建训练 run。
NDM_GPU=none reproduction/run.sh python reproduction/train.py \
  --config quadrotor-supertrack-fast --seed 0 --dry-run
```

离线数值验收见 [verification.json](results/verification.json)，归档及成员 SHA 见 [manifest.json](artifacts/manifest.json)，官方图的原表、条件和重绘产物 SHA 见 [quadrotor_speedups.json](results/quadrotor_speedups.json)。

## 解释边界

官网的 22.8×/22.6× 是 A100、4096 worlds 下，训练好的融合 WM 前向转移对 MuJoCo-Warp 四子步的吞吐比；没有计入采集、拟合、actor 反传、critic，也没有测端到端训练加速。重绘保留官方标签和舍入后的汇总表值，不把本机 16.45×/16.34× 当作相同硬件/模型条件的复现。

当前位置跟踪任务的已有结果支持优先使用 SuperTrack；SuperMimic 的姿态/角速度指标略好。样本效率结论只来自 fast seed 0，完整配方同时改变 critic、WM 参数化和优化预算；不声称固定其余变量后某个组件的因果收益。

上游没有保存全部 256 条扰动轨迹，只保留 nominal 轨迹和 evaluator 指标；本次可独立重算 nominal RMSE，扰动指标只核对原始 JSON、参数、计数和哈希。迁移 CPU 测试跳过的 GPU 项未计为通过；新公开镜像未再跑训练或性能测量。
