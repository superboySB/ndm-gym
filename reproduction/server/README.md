# 腾讯服务器复跑与部署证据

本轮服务器为 SSH alias `tencent-231`，实验目录为 `/diff/dzp_is_sb/projects/ndm-gym/causal-20261211`。源码在 `source/`，运行输出在 `source/outputs/causal-20261211/`，镜像归档和已核验的 Torch wheel 在 `images/`。本地完整结果回收到 `outputs/causal-20261211/`。`REMOTE`、`REMOTE_ROOT`、`REQUIRED_MOUNT` 和 `IMAGE` 可覆盖默认值；`REQUIRED_MOUNT=/diff` 必须是实际挂载点。复跑应选择新的目标目录、容器名和输出路径，保留已有证据。

本轮沿用已有 Docker、驱动和 CDI 配置；没有运行 apt，没有修改驱动、宿主库链接、Docker daemon 配置或全局 CDI。环境适配仅发生在派生 Docker 镜像内的 pip 包。训练与消融协议另见 [causal/README.md](../causal/README.md) 和[冻结后的协议](../protocols/causal_followup_resolved.json)。

## GPU 启动方案

启动方式直接沿用用户已验证的 `~/projects/POKRION-Speed-Drone-Policy/.runtime/deploy-8c1ff7e/compose.cdi.private.yaml`：显式 `--runtime runc`，使用服务器原有 `/var/run/cdi/nvidia.yaml`，设置 `NVIDIA_VISIBLE_DEVICES=void` 和 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。本任务通过 CDI 的完整 UUID 选择一个设备，容器内为 `CUDA_VISIBLE_DEVICES=0`。

部署时的对应关系如下；启动脚本使用 UUID，smoke 再检查 CUDA 实际返回的 UUID：

| `run.sh --gpu` | 完整 GPU UUID | 当时的 PCI bus | 当时的设备节点 |
| --- | --- | --- | --- |
| `4` | `GPU-a29a9b47-c97d-9d1e-ad93-6fae617319b2` | `00000000:81:00.0` | `/dev/nvidia3` |
| `5` | `GPU-f1bef1c2-acae-8ddb-9061-1f5ae00c906a` | `00000000:A1:00.0` | `/dev/nvidia2` |

CDI 的数字设备名、`nvidia-smi` 显示索引和 `/dev/nvidia*` 编号的顺序不同，不能直接互换。宿主只读 GPU 查询对该子进程设置 `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.580.126.20`；容器库由已有 CDI 注入。该设置没有修改宿主链接或全局环境，也没有作为驱动修复步骤。

## 迁移环境并验证 Blackwell

原镜像 `ndm-gym:reimplementation` 使用 `torch==2.11.0+cu126`。在 RTX PRO 5000 72GB Blackwell 上，它能识别设备，但第一条 `torch.randn(..., device="cuda")` 报 `no kernel image is available for execution on the device`；记录的架构列表没有 `sm_120`。因此本轮所有正式 GPU 实验统一使用 `ndm-gym:causal-cu128`，固定镜像 ID 为：

```text
sha256:0232eca4aadd5641173d0a0db10fe1485229d1a2b3a388f54ddd4445f44444b5
```

派生镜像保留 Python `3.12.16`、Torch 发行版本 `2.11.0`、MuJoCo `3.15.0`、MuJoCo-Warp `3.15.0`、Warp `1.17.0+cu12` 和 Triton `3.6.0`；通过 pip 将 Torch 换成 `2.11.0+cu128`，并安装该 wheel 要求的 CUDA 依赖。前后共 14 个包发生变化，均为 Torch CUDA 变体、`cuda-toolkit` 或 `nvidia-*` 包，其他依赖未变，`pip check` 通过。升级后的 Torch 架构列表包含 `sm_120`。

从本地已有原镜像迁移到新目录的顺序是：

```bash
bash reproduction/server/image.sh
bash reproduction/server/upload_image.sh
bash reproduction/server/sync.sh
bash reproduction/server/build_blackwell.sh

IMAGE=ndm-gym:causal-cu128 bash reproduction/server/run.sh --gpu 4 \
  --name ndm-causal-recheck-gpu4 --cpus 8 --memory 24g --cache-key recheck-gpu4 \
  --detach -- python -m reproduction.server.runtime_smoke \
  --output outputs/causal-20261211/runtime/recheck-gpu4.json
```

`image.sh` 导出现有原镜像；`upload_image.sh` 断点传输压缩包、核验 SHA256 后 `docker load`。`build_blackwell.sh` 自动调用 `wheel.sh`，将官方 Torch wheel 缓存在本机 `.runtime/wheels/`，核验官方索引的 SHA256，再传至服务器 `images/wheels/`。`Dockerfile.blackwell` 直接 COPY 该文件后用 pip 安装，避免服务器公网大文件下载阻塞；其余 CUDA 依赖在构建时联网获取。Torch wheel 的 SHA256 是：

```text
d252cf975fb18c94a85336323ad425f473df56dab35a44b00399bd70c7a3b997
```

原镜像和派生镜像均保留在 Docker 中；原镜像压缩包保留在本机 `.runtime/docker/` 及服务器 `images/`，wheel 保留在两端缓存。`runtime/` 保存镜像身份、包清单和校验证据，Git 归档不包含镜像层或 wheel 二进制。原镜像 `save/load` 后两端 image ID 表示有差异，已核验完整 `Config`、全部 `RootFS` 层、创建时间和架构一致，详见 `runtime/image-transfer-identity.json`。

本轮 GPU 4、5 的完整 smoke 均 exit 0：分别验证实际 UUID、单设备可见性、CUDA eager matmul、`torch.compile`、原版 QuadSim 的 32 worlds × 3 次物理步进，以及 22 个受保护源码文件与固定上游版本一致。这些检查验证运行环境；正式实验结论由其各自的控制、训练和真实物理评估证据给出。

## 启动、同步与回收

正式 GPU 命令均显式选择派生镜像，例如在新的输出路径运行原版配方：

```bash
IMAGE=ndm-gym:causal-cu128 bash reproduction/server/run.sh --gpu 5 \
  --name ndm-causal-example --cpus 8 --memory 48g --cache-key example \
  --detach -- python -m ndm_gym.train_quadrotor --config quadrotor-supertrack-fast \
  --flight flight-01a-ellipse --data_dir reproduction/data/drone_racing \
  --log_dir outputs/causal-20261211/example/training --seed 0

ssh tencent-231 docker logs ndm-causal-example
ssh tencent-231 docker inspect --format '{{json .State}}' ndm-causal-example
bash reproduction/server/fetch.sh --runtime-only
# 全部作业结束后回收完整原始结果：
bash reproduction/server/fetch.sh
```

`sync.sh` 校验目标挂载和符号链接后同步源码、飞行数据、必要的 Git 对象/引用及源码 SHA256 清单；排除 `.git/config`、hooks、凭据、缓存和一般输出。最初经授权上传的旧行为 checkpoint 仅作为已有输入保留；本轮正式收集使用新生成的 `preparation/training/last.pt`，其 SHA 由数据审计核验。rsync 不使用 `--delete`。**运行中不再同步源码**，保持冻结版本；文档收尾也留到运行结束后再同步。

容器源码只读，`outputs/` 单独可写；使用当前用户的 UID/GID，设置 `USER/LOGNAME`，实验期间关闭网络。默认配额为 8 个 CPU、24 GiB 主机内存、4 GiB 共享内存、单线程 BLAS/OpenMP、两个 Inductor 编译线程。`--memory` 限制主机 RAM；显存由作业实际分配。容器名须以 `ndm-causal-` 开头且唯一。默认按容器名分开缓存，`--cache-key` 可供顺序作业共享缓存；具体实际参数以 `runtime/launches/*.json` 为准。

准确度任务可以在资源允许时同卡并发，其墙钟不用于独占性能结论。本轮后端性能配对在同一张 GPU 顺序执行并交替先后，使用预先记录的热编译缓存条件。训练计时从入口参数校验后的记录点开始，包含 Torch 导入、模型/图构建、仍发生的编译、采集预热、更新、日志和最终 checkpoint；独立真实物理评估及前向 benchmark 单独测量，镜像迁移/构建和 Docker 容器启动位于该边界之外。共享 WM 准备成本对双方同计，编译缓存预热另行报告。宿主仍与其他用户作业共享，没有固定 GPU 时钟或功率。

`fetch.sh` 只读取带本任务 `ndm-gym.owner=causal-20261211` 标签的容器状态和日志，再同步输出，不停止或更改容器。`--runtime-only` 只回收运行清单、状态和日志，避免在实验期间拉取大型 replay 或完整后端轨迹。

## 证据索引与本地复核

下表证据均位于本地 `outputs/causal-20261211/runtime/`，表内路径相对该目录。最终 Git 归档以 `reproduction/artifacts/causal-20261211/manifest.json` 的实际成员为准，解包后保持相对于实验根目录的路径。

| 证据 | 可核验内容 |
| --- | --- |
| `runtime-validation.json`、`cu128-smoke-gpu4.json`、`cu128-smoke-gpu5.json` | 两卡实际 UUID、单设备可见性、`sm_120`、CUDA/compile/QuadSim smoke、受保护源检查 |
| `smoke-gpu4.log`、`containers/ndm-causal-smoke-gpu4.log` | 原 cu126 wheel 缺少设备内核的实际错误 |
| `blackwell-packages-before.txt`、`blackwell-packages-after.txt`、`blackwell-package-changes.json` | 完整前后包清单与 14 个 CUDA 包变更 |
| `blackwell-install-report.json`、`build-cu128-complete.log` | pip 安装来源/哈希、安装过程、`pip check` 与镜像导出 |
| `local-image-inspect.json`、`remote-image-inspect.json`、`image-transfer-identity.json` | 原环境传输前后的内容身份核验 |
| `blackwell-base-image-inspect.json`、`blackwell-image-inspect.json` | 派生镜像的基底与最终环境身份 |
| `image-archive.sha256`、`cu128-torch-wheel.sha256` | 原镜像归档及官方 Torch wheel 的校验值 |
| `launches/*.json`、`source-manifests/*.json`、`containers/*.{json,log}` | 实际命令、资源/缓存设置、CDI 哈希、源码哈希快照、退出状态及日志 |
| `dataset-preparation-audit.json` | 70 项 CPU 审计：新 teacher SHA、原版训练预算、三份 replay/初始化/前缀/内容哈希，以及原版 256-world 评估记录 |
| `final-deployment-validation.json` | 文档链接、4 项服务器入口测试、70 项数据审计、冻结源码哈希及 runtime 归档计划的最终复核 |

归档计划会保留运行环境的文本证据、源码哈希、完成及失败尝试；大型 replay 和完整后端状态留在本地，manifest 记录其哈希与取舍，重建说明提供收集命令。准备阶段原版 evaluator 只保存 nominal 轨迹，256 条扰动轨迹的指标由已完成的原版评估记录核验；CPU 审计没有重新运行物理仿真。

```bash
NDM_GPU=none bash reproduction/run.sh python -m pytest reproduction/server/test_server.py -q -p no:cacheprovider
NDM_GPU=none bash reproduction/run.sh env CUDA_VISIBLE_DEVICES=-1 \
  python -m reproduction.server.audit_preparation_datasets
```

CPU 审计读取已回收的 `preparation/`、`fixed/data/`、collect 命令及 suite 清单，只写审计 JSON。该步骤可以使用保留的历史 cu126 镜像执行同版本 Torch 的 CPU 运算；正式 GPU 实验统一使用上述 cu128 镜像。
