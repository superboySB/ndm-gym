# 四旋翼受控后续实验

这些是单独标记的实验协议，复用原版任务、物理、policy 和 WM；没有修改 `ndm_gym/`。历史原版配方结果仍在 [NOTE_zh.md](../NOTE_zh.md)，本轮的预先协议见 [causal_followup.json](../protocols/causal_followup.json)。

固定数据对照采用 seeds 0/1/2、真实训练数据前缀 131,072 / 524,288 / 1,048,576、accel/increment 两种 WM，以及 learned terminal value on/off。每个 WM 拟合后冻结，两个 actor 分支读取同一份 checkpoint。输入统计只取该档训练数据；holdout worlds 不参与拟合。actor 从相同随机初始化开始，行为策略另行训练。

critic 处理关闭末端 bootstrap 及其优化，其余 reward、discount、survival、H、actor 优化器及更新数保持一致。因此比较的是末端价值近似机制，两个有限 H 数值目标仍相差该末端项。离线样本轴不含行为策略准备使用的 3,137,536 次真实转移，必须连同该成本一起解释。

## 服务器运行顺序

服务器同步、镜像迁移和已验证的 runc/CDI 启动方式见 [server/README.md](../server/README.md)。不需要在服务器宿主机安装 Python 依赖或修改宿主驱动。Blackwell 使用 `ndm-gym:causal-cu128`；原始 cu126 镜像保留用于历史 CPU 验证。

先准备一次共享行为策略及 WM（单张卡）：

```bash
IMAGE=ndm-gym:causal-cu128 reproduction/server/run.sh \
  --gpu 4 --name ndm-causal-preparation --cache-key causal-shared --detach -- \
  python -u -m reproduction.causal.prepare --evaluate
```

在准备完成后生成固定数据。下面是一张卡的命令；另一张卡将 `--gpu 4` 改为 `5`，容器名及 `--shard 0` 改为另一编号。每个训练 seed 的数据只生成一次：

```bash
IMAGE=ndm-gym:causal-cu128 reproduction/server/run.sh \
  --gpu 4 --name ndm-causal-collect-0 --cache-key causal-shared --detach -- \
  python -u -m reproduction.causal.suite collect --shard 0 --shards 2 \
  --behavior-ckpt outputs/causal-20261211/preparation/training/last.pt
```

数据生成及编译 smoke 完成后，先用 GPU 4 跑 `fixed` 后端计时、GPU 5 跑 `online` 后端计时。每张卡的两个后端顺序运行：

```bash
IMAGE=ndm-gym:causal-cu128 reproduction/server/run.sh \
  --gpu 4 --name ndm-causal-backend-formal-0 --cache-key causal-shared \
  --cpus 8 --memory 48g --detach -- \
  python -u -m reproduction.causal.backend_suite --shard 0 --shards 2
```

GPU 5 对应 `--gpu 5`、容器名 `ndm-causal-backend-formal-1`、`--shard 1`。在线计时完成并释放 GPU 5 后，在同一张 GPU 5 上跑全部准确度单元，允许两个单元并发；此时 GPU 4 可以继续其固定回放计时：

```bash
IMAGE=ndm-gym:causal-cu128 reproduction/server/run.sh \
  --gpu 5 --name ndm-causal-fixed-formal --cache-key causal-shared \
  --cpus 8 --memory 48g --detach -- \
  python -u -m reproduction.causal.suite fixed --shard 0 --shards 1 \
  --workers 2 --compile --wm-updates 1000 --actor-updates 1000 \
  --horizon 32 --eval-envs 256
```

准确度运行的墙钟不能用作独占性能比较。后端计时期间该卡没有其他本任务 GPU 进程；同一配对的 physics/learned 顺序执行并交替先后。`fixed` 模式的学习输入固定，采集结果丢弃；`online` 模式使用所选后端产生的 transition。两者均在真实 MuJoCo-Warp 评估。主机与其他用户共享，未改时钟或功率；本轮不保证跨并发/冷编译逐位重复。

实际运行使用镜像不可变 ID `sha256:0232eca4aadd5641173d0a0db10fe1485229d1a2b3a388f54ddd4445f44444b5`，预算、源文件 SHA 与计时设备分工在 [resolved 协议](../protocols/causal_followup_resolved.json) 中于正式运行前冻结。准确度单元全部在 GPU 5 上执行，避免将不同 GPU 混入处理效果。

每次启动都有独立的容器及 source manifest；失败记录不覆盖。suite 仅跳过已有完成产物，未完成尝试必须先检查日志再另行处理。正式运行不能根据评估结果改变某个分支的预算、学习率或 checkpoint。

## 本地核验

```bash
reproduction/server/fetch.sh
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.analyze
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.audit_fixed_checkpoints \
  --out outputs/causal-20261211/fixed-checkpoint-audit.json
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.analysis_backend
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.backend_costs
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.plot_backend
```

核验包括固定数据及初始化 hash、normalizer、随机抽样日程、冻结 WM，以及每个 world 的逐帧距离和成功 mask。完整 flight 的位置指标为成功轨迹所有帧的平均欧氏距离；零成功时为 `null`，同时报告成功率、存活和全部轨迹距离。

固定数据的达标网格指各数据档最终 policy 成功率 ≥99%、位置均值 <20 mm；它不沿用历史在线曲线的持续 500 iteration 定义。开环 WM 误差使用 holdout 的记录命令，相对于真实下一状态；它与 policy 对参考轨迹的跟踪误差是两种指标。

完整 replay、checkpoint、评估和日志保留在本地 `outputs/causal-20261211/`。Git 证据归档保留报告复核所需的 compact 评估、checkpoint、控制及日志，并在 manifest 中列出未归档大 replay 的 SHA 与生成命令；不收录编译缓存或 Docker 镜像层。

完成全矩阵并通过本地审计后创建归档；这些命令不训练、不调用物理 evaluator：

```bash
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.archive create --dry-run
NDM_GPU=none NDM_WRITE_ARTIFACTS=1 reproduction/run.sh python -m reproduction.causal.archive create
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.archive verify \
  --root outputs/causal-20261211
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.archive unpack

# 仅从Git证据恢复并复核主指标，输出到新目录。
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.analyze \
  --root reproduction/evidence/causal-20261211 --out outputs/compact-check/fixed
NDM_GPU=none reproduction/run.sh python -m reproduction.causal.analysis_backend \
  --root reproduction/evidence/causal-20261211 --out outputs/compact-check/backend
```

归档缺少大型真实 replay 时，固定数据分析明确只核对其记录 hash；后端缺少完整状态时，从 compact 逐帧距离重建位置、成功与存活，保留 full-state 文件 SHA。完整本地核验与仅归档核验的证据层级分别记录。

源码和历史归档默认只读；`NDM_WRITE_ARTIFACTS=1` 仅为创建新归档显式开放 artifacts 写挂载，归档工具仍拒绝覆盖已存在的目录。解包写入单独的、被 Git 忽略的 evidence 目录。
