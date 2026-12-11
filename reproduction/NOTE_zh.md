# NDM Gym 四旋翼复现笔记

本分支保存原版 NDM Gym 四旋翼实验的配置、运行证据、图表和独立复跑入口。已有实验使用固定上游版本 [`f74be5a8284c10dde2dbdd206acd974456430d71`](https://github.com/Frank-ZY-Dou/ndm-gym/tree/f74be5a8284c10dde2dbdd206acd974456430d71) 的 `QuadSim / QuadTask / QuadPolicy / QuadWorldModel / QuadSuperTrack / QuadSuperMimic`，**没有使用 Crazyflow 的动力学、环境或适配器**。`ndm_gym/` 中的模型和算法不因迁移修改。本文所述运行、数据下载、依赖安装、分析和测试均在 Docker 内完成。

本次迁移没有新增训练或评估。保留的结果足以说明：官方 accurate 配方在本机 ellipse 任务上的 seed 0 精度接近官网；在已完成的 fast seed 0 对比中，SuperMimic 的环境样本效率没有超过 SuperTrack。它们是完整官方配方之间的比较，不能单独证明 critic、增量模型或 world model 的因果收益。

本页先给出模块和维度，再解释训练、物理环境、数据来源，最后列出现有实验、复跑命令与结论。短结果入口为 [官网对照](results/official_comparison.md)、[样本效率](results/sample_efficiency.md)、[fast 三 seed](results/native_results.md)、[accurate 单 seed](results/accurate_results.md)、[WM 开环与吞吐](results/world_model.md)。

## 1. SuperTrack 和 SuperMimic 是什么

SuperTrack 是一种训练方法，不是某个必须事先下载的通用无人机预训练模型。其思路是：从物理仿真采集 transition，监督拟合可微世界模型，再穿过该模型的想象轨迹优化跟踪策略。NDM Gym 在自己的 pipeline 中重实现了这一方法；这不是原论文作者的代码。

SuperMimic 同样在线拟合可微世界模型，并利用可微想象轨迹训练策略。它用折扣任务回报作为 actor 的目标，另训练一个状态价值 critic，补偿有限想象窗口以后的回报。这里也使用 NDM Gym 的重实现，不将其等同于 SuperMimic 论文作者发布的代码。

| 项目 | 官方四旋翼 SuperTrack | 官方四旋翼 SuperMimic |
|---|---|---|
| 入口类 | `QuadSuperTrack` | `QuadSuperMimic` |
| Actor 输入、输出 | 相同的 73 → 4 接口 | 相同的 73 → 4 接口 |
| WM 输入 | 相同的 13 维状态/命令特征 | 相同的 13 维状态/命令特征 |
| WM 输出 | 6 维平均线/角加速度，随后积分 | 12 维机体系状态增量，随后重建状态 |
| WM 优化目标 | 记录命令下的多步归一化状态平方误差 | 同左 |
| Actor 优化目标 | 显式跟踪误差、失败惩罚、动作正则 | 折扣奖励、存活权重、末端价值 |
| Critic | 无 | `V(x)`，73 维特征 → 1 个标量 |
| 想象窗口以后 | 没有价值 bootstrap | 用末端 critic 估计后续回报 |
| 是否 PPO | 否 | 否；没有 PPO 概率比值或 clipped surrogate |

本轮所有正式 run 的 `resume=null`，policy、WM、以及 SM 的 critic 都从头创建；WM 隐藏层随机初始化，最后一层为零初始化。前 300 次 iteration 只更新 WM，是**同一次训练的启动阶段**，不是外部预训练。`last.pt` 是这次方法运行后的产物，包含 policy、WM、normalizer、优化器，SM 还包含 critic；accurate 也保留 policy EMA。之后可以显式加载它来评估、恢复训练或测 WM 吞吐。

依据：[SuperTrack 方法说明](../docs/algorithms/supertrack.md)、[SuperMimic 方法说明](../docs/algorithms/supermimic.md)、[四旋翼算法](../ndm_gym/algos/quadrotor_algos.py)、[训练入口](../ndm_gym/train_quadrotor.py)。四旋翼专用代码的细节优先于通用 humanoid/hand 文档，例如其两种 WM 实际使用同一种多步 L2 状态损失。

## 2. State、观测、goal、action：四种不同的量

记世界位置为 `p`，机体到世界的旋转矩阵为 `R`，世界线速度为 `v`，机体系实际角速度为 `ω`。控制频率 100 Hz，`dt=0.01 s`；物理频率 400 Hz，每个控制步执行 4 个物理子步。

### 2.1 完整物理状态：13 个存储数值

内部状态为 `S=(p,R,v,ω)`；replay 和 MuJoCo 的 flat state 用四元数保存姿态。下表所有索引均从 0 开始，切片右端不包含。

| Flat state 索引 | 维度 | 含义 | 坐标系/单位 |
|---|---:|---|---|
| `[0:3]` | 3 | `p_x,p_y,p_z` | 世界系，m |
| `[3:7]` | 4 | 四元数 `q_w,q_x,q_y,q_z` | **wxyz** 顺序，表示机体到世界的姿态 |
| `[7:10]` | 3 | `v_x,v_y,v_z` | 世界系，m/s |
| `[10:13]` | 3 | `ω_x,ω_y,ω_z` | 机体系，rad/s |
| 合计 | **13** | 连续物理状态 | 无电机转速或额外控制器积分状态 |

参考帧 `f`、上一动作 `a_prev` 和 episode 步数另外保存，不属于这 13 维刚体状态。四元数的 4 个存储分量只有 3 个姿态自由度；“13 个数值”不能理解成 13 个独立物理自由度。

### 2.2 Actor 当前观测：13 维

| Obs 索引 | 维度 | 具体含义 |
|---|---:|---|
| `[0:3]` | 3 | `Rᵀ e_z`，世界向上方向在机体系的表达，代码为 `R[...,2,:]` |
| `[3:6]` | 3 | `Rᵀ v`，当前机体系线速度，m/s |
| `[6:9]` | 3 | `ω`，实际机体角速度，rad/s |
| `[9:13]` | 4 | `a_prev`，上一控制步的归一化残差动作 |
| 合计 | **13** | 不直接放入绝对位置或绝对航向 |

这是网络特征，不是上面的 13 维完整存储状态。两者维数恰好相等，内容不同。

### 2.3 Goal：5 帧 × 每帧 12 维

默认未来参考帧偏移为 `1,6,11,16,21` 个控制步，即未来 `10,60,110,160,210 ms`；超过该 flight 末尾时夹到末帧。每帧使用当前机体系计算以下特征：

| 每帧局部索引 | 维度 | 具体含义 |
|---|---:|---|
| `[0:3]` | 3 | `Rᵀ(p_ref-p)`，相对于当前无人机的位置目标，m |
| `[3:9]` | 6 | `rot6d(RᵀR_ref)`，目标相对姿态 |
| `[9:12]` | 3 | `Rᵀv_ref`，目标线速度在当前机体系的表达，m/s |

`rot6d` 取相对旋转矩阵前两列后按行展平，顺序是 `r00,r01,r10,r11,r20,r21`，不是 6 个欧拉角。5 帧按时间顺序拼接得到 60 维 goal；再与 13 维 obs 拼接得到 **73 维 actor 输入**。第 `k` 帧 goal 在总输入中位于 `[13+12k : 25+12k]`，`k=0..4`。通用输入维数是 `13+12×goal_frames`。

### 2.4 Actor 网络与 4 维残差输出

```text
73 维输入 → RunningNorm
           → Linear 512 → ELU → Linear 256 → ELU → Linear 128 → ELU
           → Linear 4 → tanh
```

两种方法使用同一个 `QuadPolicy`。网络没有循环隐藏状态，上一动作通过显式 obs 输入；输出层初始权重缩小到 0.01 倍，使起始动作接近前馈。网络输出 `a∈[-1,1]^4`：

| Action 索引 | 含义 | 残差物理尺度 |
|---|---|---|
| `a[0]` | 总推力残差 | 17 N |
| `a[1]` | 机体 x 轴角速度目标残差 | 6 rad/s |
| `a[2]` | 机体 y 轴角速度目标残差 | 6 rad/s |
| `a[3]` | 机体 z 轴角速度目标残差 | 3 rad/s |

真正送进仿真与 WM 的命令为：

```text
u = clip([T_ref, ω_ref_x, ω_ref_y, ω_ref_z]
         + [17,6,6,3] * a,
         [0,-20,-20,-20], [64.01025,20,20,20])
```

`u[0]` 是 N，`u[1:4]` 是 rad/s；这个接口称为 **CTBR：collective thrust + body rates**。它既不是欧拉姿态角命令，也不是四个电机转速。`a=0` 表示执行当前参考帧的前馈。采集时在网络外叠加标准差 0.1 的高斯探索噪声，然后将归一化动作限幅到 `[-1,1]`；评估时关闭探索。

前馈推力是 `m(a_ref+g e_z)+drag*v_ref` 在参考机体 z 轴的投影并限幅；前馈角速度从参考姿态差分获得。任务使用了已知质量、重力与阻力来帮助控制，并不是完全丢弃物理先验、只从数据输出动作。

依据：[state/obs/goal/setpoint](../ndm_gym/tasks/quadrotor_tracking.py)、[policy](../ndm_gym/policies/quadrotor_policy.py)、[旋转约定](../ndm_gym/core/rotations.py)。

## 3. WM 的输入输出与拟合目标

### 3.1 共同的 13 维输入

两个世界模型都读取：

| 索引 | 维度 | 含义 |
|---|---:|---|
| `[0:3]` | 3 | `Rᵀe_z` |
| `[3:6]` | 3 | `Rᵀv` |
| `[6:9]` | 3 | `ω` |
| `[9:13]` | 4 | **当前实际物理命令 `u`**，即前馈叠加、限幅后的 CTBR |

这里最后 4 维不是 actor obs 中的上一动作 `a_prev`。WM 不读取 reference 或 goal，也不预测 reward/termination。绝对位置和航向不影响此自由飞行模型的局部动力学，所以可从网络特征中省略；完整 `p,R` 仍用于重建下一状态。

四个命名配置的网络均为 `13 → 256 → 256 → 256 → output`，隐藏层为 Linear / LayerNorm / SiLU，输入、输出有 RunningNorm。注意类本身或裸训练入口的默认 hidden 与命名配置不同；复现应使用 `--config`，以 run 的 `args.json` 为准。

### 3.2 SuperTrack：13 → 6 加速度模型

输出还原单位后是 `[a_b(3), α(3)]`，即当前机体系表达的平均线加速度 m/s²，以及机体角速度平均变化率 rad/s²。由真实状态对计算的输出统计目标是：

```text
a_b = Rᵀ(v_next-v)/dt
α   = (ω_next-ω)/dt
```

标签包含物理仿真中重力、推力、阻力、rate servo 与刚体旋转形成的整体响应。令 `a_w=R a_b`、`n=4`、`c=(n+1)/(2n)×dt=0.00625 s`，模型重建：

```text
p_next = p + dt*(v+c*a_w)
R_next = R * Exp(dt*(ω+c*α))
v_next = v + dt*a_w
ω_next = ω + dt*α
```

这里显式保留了速度、位移与加速度的积分关系；`Exp` 是 SO(3) 旋转向量到旋转矩阵的映射。

### 3.3 SuperMimic：13 → 12 增量模型

输出还原单位后是 `[Δp_b(3), Δθ(3), Δv_b(3), Δω(3)]`：

| 输出索引 | 含义 | 监督统计目标/单位 |
|---|---|---|
| `[0:3]` | 位置增量，当前机体系 | `Rᵀ(p_next-p)`，m |
| `[3:6]` | 相对旋转向量 | `Log(RᵀR_next)`，rad |
| `[6:9]` | 线速度增量，当前机体系 | `Rᵀ(v_next-v)`，m/s |
| `[9:12]` | 实际机体角速度增量 | `ω_next-ω`，rad/s |

重建使用 `p_next=p+RΔp_b`、`R_next=R Exp(Δθ)`、`v_next=v+RΔv_b`、`ω_next=ω+Δω`。位置与速度增量分别学习，没有把加速度积分关系强加给网络；姿态仍通过 SO(3) 更新，不是逐元素相加四元数。

### 3.4 两者实际拟合的都是多步下一状态误差

上述 6/12 维目标用于解释输出物理含义、更新输出 normalizer；实际优化不只是一次单步输出 MSE：

1. 从 replay 抽取连续 8 步窗口：一个真实初态、记录的 8 条物理命令、8 个真实下一状态。
2. 递归执行 `S_hat[j+1]=WM(S_hat[j],u[j])`，第二步以后使用自己的预测状态。
3. 每步预测与真实状态比较，形成 12 维位置/旋转/线速度/角速度增量式误差，按真实单步增量标准差归一化后平方。
4. 对有效步求和，对 batch 与状态维求均值，只更新 WM 参数；梯度范数裁剪为 1。

误差尺度的下限分别为位置 0.5 mm、旋转 0.001 rad、速度 0.01 m/s、角速度 0.05 rad/s。`done` 当步保留，之后跨 reset 的步由 mask 排除。记录命令在 WM 拟合时固定，不在中途调用 actor 换动作。Normalizer 从真实采集的 transition 在线更新。

依据：[WM 全部公式](../ndm_gym/worldmodels/quadrotor.py)、[rollout loss 与采样](../ndm_gym/algos/quadrotor_algos.py)、[replay mask](../ndm_gym/buffer.py)。

## 4. Actor、critic、reward 各自训练什么

### 4.1 共享的解析任务 reward

每步 reward 是一个标量，使用推进后状态与推进后参考帧的误差：

```text
r = 0.01 * [
    2.00 * exp(-position_distance² / 0.3²)
  + 1.00 * exp(-rotation_angle² / 0.5²)
  + 0.50 * exp(-linear_velocity_distance² / 2.0²)
  + 0.25 * exp(-body_rate_distance² / 4.0²)
  - 0.05 * mean((a-a_prev)²)
]
```

四个误差单位依次是 m、rad、m/s、rad/s，外层 0.01 是控制步秒数。位置、速度和角速度项使用三维欧氏距离，姿态项使用 SO(3) 相对旋转角。真实环境偏离参考超过 1 m 或出现非有限状态会失败；训练期还在最长 5 s 或 flight 末帧结束 episode 并 reset，完整评估则不执行这种中途 reset。

### 4.2 SuperTrack 的 actor 不直接最大化这个 reward

它在 WM 中展开 H 步，累积位置逐坐标 L1、姿态旋转角、速度逐坐标 L1、机体角速度逐坐标 L1。命名配置的每项权重为 `reward_weight/(error_width×H)`，即 `st_task_weights`；再加入软失败惩罚 `st_fail_w=2`，以及 `st_reg=0.01` 乘以 `mean(a²)+mean(abs(a))` 的动作正则。想象动作额外叠加 `st_imag_noise=0.1` 的噪声。

它计算 reward 供日志诊断，但直接跟踪损失才是 actor 的优化目标；基础跟踪项不乘 SM 的 survival 权重。它没有 critic，不从 PPO advantage 学习，也没有 horizon 外的价值补偿。

### 4.3 SuperMimic 的 actor 最大化想象回报

```text
J = Σ[t=0..H-1] γ^t * c_t * r_t + γ^H * c_H * V(x_H)
c_t = Π[j<t] (1-d_j)
d_j = sigmoid((position_error_j - 1.0 m)/0.1 m)
actor loss = -mean(J)
```

默认 `γ=0.99`。`d` 是想象轨迹的可微软终止概率，`c` 是存活权重。WM 与 critic 的**参数**在 actor 更新时冻结，但保留对输入状态和动作的导数，所以任务目标能够沿 `actor → action → WM → future state → objective` 反传给 actor。

SM 的 critic 与 actor 读取同一组 **73 维 obs+goal 特征**，网络为 `RunningNorm → 256 → 128 → 1`，输出未来状态价值 `V(x)`。它不是输入当前 action 的 `Q(x,a)`，也不负责预测下一状态。Actor 更新后，将想象轨迹 detach，用如下 λ-return 构造标签，单独 MSE 拟合 critic：

```text
R_t = r_t + γ*(1-d_t)*[(1-λ)*V(x_(t+1)) + λ*R_(t+1)]
λ = 0.95；末端从 V(x_H) bootstrap
```

默认每轮 actor 更新后训练 critic 5 个 epoch、每 epoch 4 个 minibatch。这增加计算开销，但不增加真实环境样本。Actor 的梯度不是对采样动作的 log-prob 做策略梯度估计，而是穿过可微 WM 的路径导数。

依据：[两种 policy_update](../ndm_gym/algos/quadrotor_algos.py)、[reward/termination](../ndm_gym/tasks/quadrotor_tracking.py)、[critic 网络](../ndm_gym/policies/critic.py)。

## 5. 数据来自哪里，NDM 是否仍有明确动力学

### 5.1 两条数据来源

| 数据 | 来自哪里 | 用途 |
|---|---|---|
| 参考 flight | 公开真实飞行记录 Race Against the Machine v3.0.0 | 目标位姿、速度、前馈、训练 reset 起点、reward 和误差 |
| WM 监督 transition | 当前 actor 加探索噪声，在本项目 MuJoCo-Warp 仿真中在线交互 | `(S,u,S_next)` 的受控动力学监督 |

公开记录主要读取时间戳、动捕位置和四元数；原始姿态按 wxyz 保存，gate 位姿只供渲染。本轮官方未读取真实电机输入去辨识真实飞机动力学，也没有对飞行员动作做行为克隆。位姿先补缺失、12 ms Gaussian 平滑，取高度大于 0.5 m 的飞行部分，再重采样到 100 Hz；线速度、加速度与机体角速度由位姿差分获得。

因此，WM 的标签不是“公开数据里相邻两帧真实飞机状态”，而是“当前命令作用在自建仿真后产生的下一状态”。这里“真实 transition”是相对于 WM 想象 transition 而言，指物理仿真，**不表示在真机上在线交互**。本轮使用 `flight-01a-ellipse`：处理后 1735 帧、17.34 s，最高速度约 21.66 m/s。下载器生成全部 18 条 autonomous flight，本轮正式训练只用这一条 ellipse。

依据：[原版下载器](../tools/download_drone_racing.py)、[预处理](../ndm_gym/motion/sources/drone_racing.py)、[数据集仓库](https://github.com/tii-racing/drone-racing-dataset)、[官方任务说明](../docs/tasks/quadrotor.md)。原始数据采用 CC BY 4.0。

### 5.2 物理环境明确存在，WM 是它的可微代理

NDM 的四旋翼不是只有一张数据表。`QuadrotorSpec` 显式定义 domain，生成单个自由刚体 MJCF；MuJoCo-Warp 负责真正的状态转移。重力、刚体惯量、推力、线性阻力、rate servo、控制限幅都在物理侧。

| 物理量 | 官方默认值/实现 |
|---|---|
| 质量 | 0.87 kg，含电池，来自真实飞机论文规格 |
| 对角电机距离 | 0.215 m，来自论文规格 |
| 推重比 | 7.5，最大总推力 64.01025 N，来自论文测量 |
| 主惯量 | `(0.0029,0.0024,0.0050)` kg·m²，作者估计 |
| 线性阻力 | 0.35 N·s/m，平移关节 damping，作者估计 |
| rate 比例增益 | `(0.145,0.12,0.10)` N·m·s/rad，作者估计 |
| rate 响应尺度 | roll/pitch 约 20 ms，yaw 约 50 ms |
| 力矩上限 | `(2.0,2.0,0.3)` N·m |
| 命令角速度上限 | 各轴 ±20 rad/s |
| 物理积分 | MuJoCo Euler，2.5 ms；每个 10 ms 控制步保持命令并执行 4 子步 |
| 推力与 rate loop | 机体 z 轴 site motor；三轴 site velocity servo 在每个物理子步生成力矩 |
| 接触 | 关闭；当前任务在空中跟踪，不评估碰撞通过门洞 |

从控制接口看，可概括为 `m*v_dot = thrust*R*e_z - m*g*e_z - drag*v`，角运动由刚体惯量、陀螺项和限幅后的比例 rate-servo 力矩决定；实际离散实现以 MuJoCo 为准。没有四电机转速、一阶电机滞后、分配器或 PID 积分器等额外隐状态。WM 学的是 `刚体+阻力+rate servo` 对 CTBR 命令的整体响应。

本轮训练用固定 nominal 参数，没有物理参数 domain randomization。随机参考起点、状态扰动、探索噪声是采样随机化，不能称为随机质量/惯量。官方 evaluator 提供 `--mass_scale / --inertia_scale / --drag_scale`，可在评估时换物理参数，但保留 policy 与 reference；本轮已完成结果均为三项 scale=1，没有把官网的跨 domain 或 zero-shot 结果算作本地实验。

依据：[完整物理 spec/MJCF](../ndm_gym/robots/quadrotor.py)、[物理仿真](../ndm_gym/sim/rigid/quadrotor_sim.py)、[domain scale 评估](../ndm_gym/evaluate_quadrotor.py)。

### 5.3 与直接可微物理训练的实质区别

忽略机体尺寸差别，关键是**动作接口、状态完备性，以及 actor 梯度穿过哪里**。这里 actor 输出 CTBR 的前馈残差，完整刚体状态即可描述本任务仿真的一步响应；在带转子动力学或有记忆的控制器环境中，状态通常还要包含相应隐状态，不能只把网络输入换成相同维数就视为对齐。

直接可微物理路径可以沿解析/数值物理状态转移反传；本 NDM 训练路径的 actor 梯度穿过学习得到的 WM，真实 MuJoCo-Warp 负责采集和最终闭环验证。它仍依赖明确的物理环境，只是策略优化时使用神经代理来提供导数。代理的速度优势需要抵扣采集与拟合成本，代理梯度是否有偏也需要控制实验验证。本次迁移没有实现跨模拟器的同任务实验，现有结果不能回答哪个模拟器整体更优。

## 6. 从交互到训练，再到独立评估

```mermaid
flowchart TD
    REF[公开位姿参考与解析Task] --> PI[Actor：73维特征→4维残差]
    PI --> CMD[参考前馈+残差与限幅：4维CTBR]
    CMD --> SIM[MuJoCo-Warp真实物理转移]
    SIM --> BUF[Replay：s,u,s_next,a_prev,f,done]
    BUF --> FIT[8步记录命令窗口，多步状态误差]
    FIT --> WM[更新世界模型]
    BUF --> START[抽真实起点和参考帧]
    START --> IMAG[Actor→命令→冻结参数的WM，展开H步]
    WM --> IMAG
    REF --> IMAG
    IMAG --> OBJ[ST直接损失 / SM折扣回报+末端价值]
    OBJ --> UP[经WM反传，只更新Actor]
    UP --> PI
    IMAG --> V[仅SM：detach后另训Critic]
    PI --> EVAL[关探索，在真实物理环境完整飞行评估]
```

训练外层顺序：

```text
初始化 reference、QuadSim、policy、WM、replay（SM还建critic）
warmup 32次：每个world走1个真实控制步，填replay与normalizer
for iteration = 1..预算:
    当前policy + 探索，在每个world收集1个真实控制步
    存transition并更新真实数据normalizer
    抽replay窗口，做4次WM更新
    iteration > 300时:
        从replay抽起点，通过WM想象H步，更新policy
        SM将轨迹detach，再更新critic
    写日志和按配置保存checkpoint
```

2048 个并行 world 每 iteration 提供 2048 次新真实转移。Replay 重用与想象 rollout 都不算新的物理交互。WM 的 8 步拟合窗口、actor 的 64/100 步想象窗口、真实训练 episode 最长 500 步、最终完整 1734 步飞行评估，是不同长度。

最终评估只加载 policy 在真实物理仿真里闭环执行；每 10 ms 重新获得真实状态/参考生成动作，**不使用 WM 作为测试环境来给自己打分**。WM 也不在控制时做在线 MPC 搜索。默认 evaluator 从 256 个扰动起点整段飞行，并另外保存零扰动 nominal 轨迹与前馈-only 对照；飞行中不 reset。

## 7. 已有实验、官网对照与结论

### 7.1 实际完成范围

| 实验 | 训练范围 | 评估条件 | 现有证据 |
|---|---|---|---|
| 官方 fast | ST/SM 各 seeds 0/1/2，1500 iter，共 6 次完整训练 | 最终 checkpoint，各 256 个扰动起点 | [逐 run/均值](results/native_results.md) |
| 官方 accurate | ST/SM 各 seed 0，6000 iter，共 2 次完整训练 | 最终 checkpoint，各 256 个扰动起点 | [accurate 表](results/accurate_results.md) |
| fast 样本效率 | 重用上面的 seed 0 每 50 iter checkpoint，无新增训练 | 每方法 30 点，每点 64 个扰动起点，共 60 点 | [曲线与点表](results/sample_efficiency.md) |
| WM 诊断 | 重用 fast 两个 seed 0 的最终 WM，无新增训练 | 4096 worlds，1/8/32/64/100 步预测与推理吞吐 | [WM 报告](results/world_model.md) |

accurate 原先计划两种方法各 3 seeds，用户随后取消追加训练：**2 完成、1 中断、3 未启动即取消**。ST seed 1 的训练日志到 iteration 5350，最后已保存 checkpoint 为 4000；它不进入最终精度或耗时均值。不把它当作模型不收敛，也不把被取消的 seed 算成完成。

首个 fast ST seed 0 在 iteration 1 前因容器映射 UID 无 passwd 用户名导致 Torch 编译器 `getpass` 失败，耗时约 3.19 s。只增加容器 `USER=LOGNAME=ndm` 后使用 `seed0-r1` 重试，模型、损失、物理和配置均未改；原失败目录与 attempt history 保留。迁移后的证据包同时保留该故障及 accurate 中断记录，重试的正式耗时不冒充所有尝试的总成本。

### 7.2 官网 accurate ellipse：数值已接近，统计与时间边界不同

官网固定版本 [quadrotor results](https://github.com/Frank-ZY-Dou/ndm-gym/blob/f74be5a8284c10dde2dbdd206acd974456430d71/benchmarks/quadrotor_racing_tracking/results.md) 对应同名 accurate 配方。这里对照的都是 ellipse、最终 checkpoint、256 个扰动起点、评估 seed 0：

| 方法 | 官网位置 mm，3 seeds 均值±SD | 本机位置 mm，seed 0 | 本机成功率 | 官网 trainer min | 本机 trainer min | 本机训练子进程 min |
|---|---:|---:|---:|---:|---:|---:|
| SuperTrack accurate | 3.06±0.01 | **3.0544** | 100%（256/256） | 13.2±0.0 | 10.429 | 10.505 |
| SuperMimic accurate | 5.71±0.15 | **5.5908** | 100%（256/256） | 17.6±0.0 | 17.862 | 17.937 |

位置是**成功轨迹各帧欧氏位置误差均值**，不是 RMSE。官网用 A100 40GB SXM4，本机是 RTX 4070 Ti SUPER 16GB，驱动 580.126.09；软件、编译缓存、计时边界与评估调度没有统一。官网 accurate 每 250 iter 穿插评估，本机训练后单独评估。因此只能说本机单 seed 精度复现到官网量级，不能从分钟数宣称训练加速，也没有完成官网 lemniscate、race track、all、piloted、zero-shot 或三 seed 全表。

同两份本机 accurate seed 0 评估中，ST/SM 姿态均值为 **2.103°/1.943°**，速度误差 **0.0301/0.0433 m/s**，机体角速度误差 **0.2093/0.1541 rad/s**。SM 在姿态和角速度项更低，ST 在位置和线速度项更低；不把位置单项结论扩大成所有物理量都占优。

### 7.3 fast 三 seed：两种原版配方都学会了任务

| 方法 | 外部训练 s，均值±样本SD | 上游训练时钟 s | 成功轨迹位置均值 mm | 成功率 | nominal 单轨迹 RMSE mm |
|---|---:|---:|---:|---:|---:|
| SuperTrack fast | 62.11±20.63 | 57.66±20.51 | **5.936±0.392** | 100% | 3.736±0.460 |
| SuperMimic fast | 107.92±19.87 | 103.55±19.70 | **10.039±1.519** | 100% | 7.952±1.829 |

缓存依次共享，首个和后续 seed 编译命中不同，不把这个表当作严格控制缓存后的算法速度比较。其 256-world 最终评估与下一节 64-world 曲线分开保存：即使 checkpoint 相同，扰动 world 数不同，也不能把两表的细微数值差异当成训练变化。

### 7.4 单 seed 样本效率：当前证据没有显示 SM 高于 ST

![同真实交互预算的位置误差与成功率](results/sample_efficiency.svg)

仅用既有 fast seed 0 的所有 30 个 checkpoint，分别调用原版 evaluator；完整 flight、不 reset、无探索、physics scale=1、评估 seed 0。结果以环境数据量作为横轴，额外评估的费用另列：

| Iteration | 真实转移，含 warmup | ST 位置均值 mm | SM 位置均值 mm | ST/SM 成功率 |
|---:|---:|---:|---:|---:|
| 450 | 987,136 | 24.2476 | 64.3879 | 100% / 100% |
| 500 | 1,089,536 | 16.7766 | 37.3111 | 100% / 100% |
| 600 | 1,294,336 | 9.8036 | 20.3417 | 100% / 100% |
| 650 | 1,396,736 | 9.4000 | 19.3782 | 100% / 100% |
| 1500 | 3,137,536 | 5.8431 | 10.3320 | 100% / 100% |

达标采用官方 `time_to.sh` 的规则：成功率 ≥99%、位置均值 **严格小于** 20 mm，随后连续保持 500 iteration，按每 50 iter checkpoint 判断，不插值。

| 方法 | 稳定达标窗口起点 | 可确认迭代 | 起点真实转移含 warmup | 确认时真实转移含 warmup | 起点原训练时钟 | 额外 30 点评估 |
|---|---:|---:|---:|---:|---:|---:|
| ST fast | 500 | 1000 | **1,089,536** | 2,113,536 | 48.308 s | 265.05 s |
| SM fast | 650 | 1150 | **1,396,736** | 2,420,736 | 65.744 s | 265.38 s |

在这个 seed 和完整官方 fast 配方下，SM 达标窗口起点约多用 **28.2%** 的真实转移。窗口起点是回看曲线确定的，不能在该点立即确认“之后保持 500 iter”；在线确认要继续交互到表中的确认迭代。这两次训练实际都完成到 1500，各收集 3,137,536 次真实转移。

真实数据计数为 `(iteration+32)×2048`，不含 warmup 的主循环计数为 `iteration×2048`。同样真实预算不等于同样计算预算：

| 1500 iter 累计请求 | ST fast | SM fast |
|---|---:|---:|
| 真实转移，含 warmup | 3,137,536 | 3,137,536 |
| WM replay 窗口数 | 6,144,000 | 12,288,000 |
| Replay 转移槽位，8步/窗口 | 49,152,000 | 98,304,000 |
| 想象 actor 起点 | 1,228,800 | 2,457,600 |
| 想象 actor 转移槽位，64步/起点 | 78,643,200 | 157,286,400 |

Replay 重复抽样、mask 和想象计算均不增加独立真实样本。SM 另有 critic 计算。曲线是用户修改范围后的事后探索、单个训练 seed；没有跨 seed 误差带，也未独立核对逐 world 初态哈希，不能声称配对随机初态的严格消融或稳定的总体排序。

### 7.5 WM 开环误差和吞吐说明了什么

来自原版 `ndm_gym.wmbench.speed_quadrotor`，每方法只用 fast seed 0、1500 iter 的最终模型。给定物理仿真中记录的同一命令序列递推，误差是**预测相对真实物理状态的平均欧氏位置误差**，不是参考轨迹控制误差或 RMSE：

| 预测长度 | 时间 | 有效 worlds | ST acceleration，mm | SM increment，mm |
|---|---:|---:|---:|---:|
| 1 | 0.01 s | 4091 | 0.0273 | 1.1978 |
| 8 | 0.08 s | 4077 | 0.5434 | 3.8936 |
| 32 | 0.32 s | 4022 | 5.4306 | 8.5771 |
| 64 | 0.64 s | 3954 | 19.4621 | 16.0717 |
| 100 | 1.00 s | 3871 | 44.8593 | 33.5672 |

有效 worlds 受官方 episode mask 限制；不是全部 4096 都完成每个 horizon。本轮 ST 单步较准，但 100 步误差更大。闭环控制每步重新接收真实观测，所以该开环累计误差与几毫米跟踪误差并不矛盾。两个 WM 来自各自策略采集的数据，不能把这一表当作固定数据的参数化消融。

前向吞吐在同一张桌面 GPU 上，4096 worlds，50 步预热，5 次各 500 步取中位数，`warm_seconds=0`：

| 路径 | ST，百万world-steps/s | 相对本轮物理 | SM，百万world-steps/s | 相对本轮物理 |
|---|---:|---:|---:|---:|
| MuJoCo-Warp，4个物理子步 | 5.413 | 1× | 5.457 | 1× |
| 普通 fp32 WM | 13.272 | 2.45× | 13.217 | 2.42× |
| 融合 fp32/TF32、MLP单kernel | 89.070 | 16.45× | 89.166 | 16.34× |

融合模型通过上游数值一致性检查；这是**已经训练好的 WM 的前向步进**，不计采集、WM 拟合、actor 反传或 critic。官网 A100 的 acceleration/increment 图为 22.8×/22.6×；其硬件、模型训练预算、优化配置不同，本轮不是对该速度比的精确复制，更不能把它解释为训练加速 16 倍。本机 GPU 无固定时钟/功率限制，结果只作本轮参考。

### 7.6 官网 `speedups.webp` 的无人机 22.8× / 22.6× 到底是什么

官网 [总览图 `docs/media/speedups.webp`](https://github.com/Frank-ZY-Dou/ndm-gym/blob/f74be5a8284c10dde2dbdd206acd974456430d71/docs/media/speedups.webp) 中两条 racing quadrotor 的数据来自 [A100 原始吞吐表](https://github.com/Frank-ZY-Dou/ndm-gym/blob/f74be5a8284c10dde2dbdd206acd974456430d71/benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator) 的 **4096 worlds** 行。下图重绘这两条官方结果，再在表中对照本机已有测量；绘图只读取已有数字，没有重跑实验。

![官方无人机两条加速及推理路径分解](results/quadrotor_speedups.svg)

保存的图表与来源：[PNG](results/quadrotor_speedups.png)、[SVG](results/quadrotor_speedups.svg)、[数值 CSV](results/quadrotor_speedups.csv)、[条件与 SHA-256 JSON](results/quadrotor_speedups.json)、[绘图脚本](analysis/plot_quadrotor_speedups.py)。上半图按各自物理步耗时归一化，下半图展示普通 WM 到融合推理的吞吐变化。

| 数据来源 | 物理模型，百万world-steps/s | 融合WM，百万world-steps/s | 图中吞吐比 |
|---|---:|---:|---:|
| 官方 A100，SuperTrack acceleration | 3.26 | 74.3±0.23 | **22.8×** |
| 官方 A100，SuperMimic increment | 3.27 | 73.7±0.70 | **22.6×** |
| 本机 4070 Ti SUPER，ST fast seed 0 | 5.413 | 89.070 | **16.45×** |
| 本机 4070 Ti SUPER，SM fast seed 0 | 5.457 | 89.166 | **16.34×** |

读图时应保留四点：

1. **分母是什么。** `world-step` 是一个 10 ms 控制步；物理基线在该步内执行 4 次 2.5 ms 的 MuJoCo-Warp 子步。4096 worlds 是批量并行环境数，不是 4096 次训练。**M world-steps/s 是 GPU 对全部并行 worlds 的聚合吞吐**，不是单架飞机的控制频率或飞行速度。`74.3/3.26≈22.8`；`73.7/3.27≈22.54`，略不同于官网 22.6 标签。表中只有舍入后的汇总，没有原始计时及比值聚合细节，因此无法从显示值还原精确倍数；保留官网原标签，不将显示值当作未舍入测量。
2. **分子不只是随手调用 MLP。** 官方把输入特征/归一化与输出反归一化/积分分别融合成两个 Triton kernel；fp32 网络内部使用 TF32 矩阵乘，整个多层 MLP 放在单个 kernel 中，隐藏激活留在片上；状态保留旋转矩阵并使用两套 buffer，逐步 CUDA Graph 切换。普通训练路径的 WM 在同一 A100 表中只有 **9.02/9.30 M world-steps/s**，相对物理约 **2.77×/2.84×**；融合前后处理而逐层编译网络为 **63.9/62.1**，完整单网络 kernel 才到 **74.3/73.7**。22 倍结果依赖专门的融合推理路径。
3. **官方条件是什么。** 空闲的单张 A100 40GB SXM4，4096 worlds，先 50 步及额外 2 s 预热，再每次 500 步、5 次取中位数；WM 来自 ellipse 上训练 6000 iter 的 selected 配方，acceleration/increment 都是 256×3 MLP，每个方法 seeds 0–2 统计。它们不是本文本地 fast 1500-iter 模型，也不能把 contributed study 的 selected 配方与后来 named accurate 配方混成同一批 checkpoint。
4. **这个倍数回答什么。** 它回答训练好的神经代理“一步向前推演状态”比本轮物理步进快多少。它不包含在线交互采集、WM 拟合、actor 反传、critic、训练编译等成本；不代表完整训练快 22 倍，也不代表真机飞行快 22 倍或预测精度提高 22 倍。

本机模型只测两个 fast seed 0，预热参数 `warm_seconds=0`，硬件、checkpoint、缓存和时钟条件也不同，因而没有复现官方相同 checkpoint/同设备的 22.8×/22.6×。本机倍数更低同时伴随物理和 WM 两端都更高的绝对吞吐，不能单看比值判定模型“变慢”；它们只是两套条件各自的归一化结果。

### 7.7 已有 policy 与 reference-command 对照

原版最终 evaluator 同时评估前馈-only：直接执行 `T_ref,ω_ref`，不加 actor 的闭环修正。在本机 accurate seed 0、相同 ellipse 和 256 起点下，ST/SM policy 均完整飞行 **17.34 s、100% 成功**；前馈-only 为 **0% 成功、平均存活 1.469 s**。零成功时其成功轨迹误差未定义，不能填 0 mm。

这说明当前参考前馈不足以在该物理模型中稳定闭环跟踪，训练出的 policy 修正有效。它没有拿掉训练期 WM 后重新训练同一 actor，因而**不是 WM 有无消融**；还同时比较了闭环控制与开环命令。两种算法的前馈-only 数字一致，也不等于其训练数据逐 world 相同。

### 7.8 已控制和仍未控制的变量

| 比较问题 | 已有结果控制了什么 | 仍同时改变/未验证什么 | 允许的结论 |
|---|---|---|---|
| accurate 对官网 | 同 commit、命名配方、ellipse、最终评估语义 | 1 seed 对 3 seeds、GPU/软件/缓存/评估时序 | 单 seed 精度接近，不宣称速度提升 |
| fast ST 对 SM 样本效率 | 同任务、2048 worlds、真实转移预算、H=64、评估点网格与条件 | WM、actor目标、critic、batch、学习率细节、各自采集分布 | 本 seed 的完整配方中 SM 未更省真实样本 |
| fast 与 accurate | 相同官方任务/原版接口 | iter、H、batch、LR、EMA 等同时变 | 更长 accurate 配方最终更准，非 horizon 单项消融 |
| acceleration 对 increment | 同输入/基础网络尺度、同WM状态损失 | 算法、数据分布、优化计算 | 报告预测误差形状，不归因参数化 |
| 普通与融合 WM | 同 checkpoint、给定数值检查 | TF32/融合实现和时序 | 本轮前向推理吞吐改善，不代表训练收益 |
| WM 对 MuJoCo-Warp | 同一轮计时、同world数、同10ms控制步 | 神经代理与4子步物理的计算实现 | 每控制步前向吞吐比，非端到端训练加速 |
| 开环预测长度 | 各自固定WM、记录命令序列、同误差口径 | 随horizon变化的episode有效mask，两个方法数据各自采集 | 递推误差随长度增长，不跨mask虚构全样本误差 |
| policy 对前馈-only | 同任务/物理/完整flight评估 | 闭环修正对开环参考命令，非训练算法唯一因素 | 当前policy控制有效，不是WM有无消融 |
| WM 有无、critic 有无、domain鲁棒性 | 本轮未做严格控制实验 | 缺少固定其余变量的对照 | 不给因果或跨domain结论 |

官网另有系统与配置实验，但本地没有重新跑那些消融，不将官网结论写成本轮测量。两个方法都用了 WM，所以它们之间的差异本身不能证明“WM 优于明确动力学”。

## 8. 独立 Docker、数据和命令

以下命令都从本仓库根目录执行，只使用本仓库内容。宿主机只需已有 Docker、NVIDIA 驱动与 Docker GPU runtime，不安装 Python 包、不 `source` 外部项目。历史实验的原始 Docker 身份保留在证据中；独立 Dockerfile 为新机器提供同版本关键依赖的环境，不把新镜像身份伪称为历史镜像。

```bash
reproduction/run.sh build
NDM_GPU=none reproduction/run.sh verify
NDM_GPU=none reproduction/run.sh python --version
NDM_GPU=none reproduction/run.sh python -m pip check
```

关键历史版本为 Python 3.12.16、Torch 2.11.0+cu126、MuJoCo/MuJoCo-Warp 3.15.0、Warp 1.17.0+cu12、NumPy 2.3.5、Triton 3.6.0；精确包清单与镜像信息随原始元数据保留。四旋翼不需要安装完整 Isaac Lab/Newton 栈。容器将训练源码只读挂载，数据与本仓库复现输出另设可写位置；`USER/LOGNAME=ndm` 解决上述用户名查询问题。

新 Dockerfile 使用公开、固定 digest 的 Python 3.12.16 slim 基础镜像，对齐历史 Python 依赖版本，并加入 CPU 绘图依赖。它不要求已有私有研究镜像，也不引用其他本地项目。**相同包版本不等于历史镜像的 OS/镜像 ID 逐字节相同**；迁移后的构建与 CPU 核验单独记录，没有新增训练来验证新镜像的性能与旧环境完全相等。

### 8.1 查看已有结果：不训练、不评估

`artifacts/` 中的压缩包保存原始日志、JSON、checkpoint、协议和当时记录器；[manifest.json](artifacts/manifest.json) 用 SHA-256 清单核验其完整性。6 个 fast 完成 run 各一包，另有 fast 计划与启动失败、accurate、60 点 sample-efficiency、上下文与 WM 证据包。解包后的大文件放入被 Git 忽略的 `evidence/`。`analysis/` 中的分析程序只从本仓库证据读取，重新生成 `results/` 的表与图。它不会调用训练或 evaluator。

完整的离线核验/汇总命令以 [分析入口](analysis/evidence.py) 的 CLI 为准；归档内旧命令仅是不可变的历史来源，不是本分支运行入口。现有可执行命令使用当前仓库根目录下 `ndm_gym/`，无需外部工作区、软链接或 `PYTHONPATH` 指向其他项目。

```bash
# 仅解包、核验和重建已有报告/曲线，不启动GPU、不调用train/evaluator。
NDM_GPU=none reproduction/run.sh python reproduction/analysis/evidence.py all

# 从固定版本的官方A100表重绘官网两条无人机速度图，不进行测量。
NDM_GPU=none reproduction/run.sh python reproduction/analysis/plot_quadrotor_speedups.py
```

### 8.2 数据下载或重新转换

本分支同时保存 18 条已转换 flight 的小体积 NPZ 与来源记录。需要从官方 release 重新获取时：

```bash
reproduction/run.sh download
```

约 5GB 原始 archive 分 3 个 part，原版下载器逐 part 核验上游 SHA-256，再转换为 18 条 flight，默认删除 archive。正式训练实际输入 NPZ 的 SHA-256 可与历史证据对照；参考预处理在加载时由原版代码执行。

### 8.3 单次原版训练命令：只作复现说明，本次迁移未执行

所有训练仍调用本仓库的原始模块。用新的日志目录，避免覆盖已有证据。下面每条是一个方法、一个 seed 的独立实验；无需先训 ST 才能训练 SM。

```bash
reproduction/run.sh python reproduction/train.py \
  --config quadrotor-supertrack-fast --seed 0 --evaluate

reproduction/run.sh python reproduction/train.py \
  --config quadrotor-supermimic-fast --seed 0 --evaluate

reproduction/run.sh python reproduction/train.py \
  --config quadrotor-supertrack-accurate --seed 0 --evaluate

reproduction/run.sh python reproduction/train.py \
  --config quadrotor-supermimic-accurate --seed 0 --evaluate
```

记录器只运行一个配置/flight/seed；默认数据为 `reproduction/data/drone_racing`、flight 为 `flight-01a-ellipse`，输出为 `outputs/<config>/<flight>/seed<seed>`，拒绝覆盖既有目录。它实际调用 `python -m ndm_gym.train_quadrotor --config ... --flight ... --seed ... --data_dir ... --log_dir ...`；上面显式提供 `--evaluate`，训练后才调用原版 evaluator。去掉该选项则只训练。记录器额外负责固定源码、参数、计时与日志记录，批量多 seed 不会自动启动。要给新的 accurate run 另外保留每 50 iter 的曲线，可显式加 `--keep-checkpoints --checkpoint-every 50`；这是保存调度变化，不算历史原样 accurate 配方结果。

fast 历史三 seed 对应上述两个 fast 命令分别将 `--seed` 设为 0、1、2，每次使用不同目录；不需要重新启动这些批量实验来查看本分支结果。原 accurate 多 seed 计划已经取消，不默认启动剩余 seed。

| 配置 | ST-fast | SM-fast | ST-accurate | SM-accurate |
|---|---:|---:|---:|---:|
| Iterations | 1500 | 1500 | 6000 | 6000 |
| Worlds | 2048 | 2048 | 2048 | 2048 |
| WM hidden | 256×3 | 256×3 | 256×3 | 256×3 |
| Policy batch | 1024 | 2048 | 4096 | 4096 |
| WM batch | 1024 | 2048 | 2048 | 2048 |
| WM 窗口 | 8 | 8 | 8 | 8 |
| Policy horizon | 64 | 64 | 100 | 100 |
| 基础 LR | 4e-4 | 4e-4 | 8e-4 | 4e-4 |
| LR decay iter | 6000 | 6000 | 6000 | 6000 |
| Policy / WM optimizer | Muon/Muon | Muon/Muon | Muon/Muon | Muon/Muon |
| Policy EMA | 无 | 无 | 0.995 | 0.995 |

四种配方均保留原版 fused optimizer、masked reset、无 host sync 采集、collection/update CUDA Graph 等设置；原版 Muon 依赖 Torch 私有接口，因此不能随意替换 Torch 版本。`configs.py` 的共享字符串还包含 policy LR 倍率、ramp 等细节，完整参数以源码及历史 `args.json` 为准，不凭这张摘要表手工重写。

### 8.4 真实物理闭环评估、样本曲线和 WM 诊断

以下按已有 ST checkpoint 示范，替换为对应 SM/accurate 路径即可。输出使用新目录，不改历史证据。

历史 checkpoint 内的 `args.data_dir` 保留原始记录；因此复用它时必须像下面一样**显式提供本仓库的 `--data_dir`**，该参数优先于存档路径。不要直接调用一个不传数据目录的历史辅助脚本；当前离线图表重建和显式数据参数的原版 evaluator/WMbench 都能在本仓库闭环运行。

```bash
# 与最终256-world表一致的物理闭环评估；含nominal和前馈-only对照。
reproduction/run.sh python -m ndm_gym.evaluate_quadrotor \
  --ckpt reproduction/evidence/native/quadrotor-supertrack-fast/flight-01a-ellipse/seed0-r1/training/last.pt \
  --data_dir reproduction/data/drone_racing --num_envs 256 --seed 0 \
  --out outputs/fresh/supertrack-fast-seed0/evaluation

# 与样本效率曲线相同的64-world、关闭前馈对照评估；每方法iter=50,100,...,1500。
reproduction/run.sh python -m ndm_gym.evaluate_quadrotor \
  --ckpt reproduction/evidence/native/quadrotor-supertrack-fast/flight-01a-ellipse/seed0-r1/training/ckpt_000500.pt \
  --data_dir reproduction/data/drone_racing --num_envs 64 --seed 0 --no_reference \
  --out outputs/fresh/sample-efficiency/supertrack/iter500

# 训练完成后的WM预测误差和融合推理吞吐，不是训练计时。
reproduction/run.sh python -m ndm_gym.wmbench.speed_quadrotor \
  --ckpt reproduction/evidence/native/quadrotor-supertrack-fast/flight-01a-ellipse/seed0-r1/training/last.pt \
  --data_dir reproduction/data/drone_racing \
  --num_envs 4096 --copy fp32 --fused --compile kernel \
  --out outputs/fresh/wm-supertrack-seed0.json
```

这些 GPU 命令用于说明已有实验如何复现，迁移没有执行。单 seed 样本效率的完整 60 点已经存在，无需重新评估；生成图表应优先走 CPU 分析入口。

### 8.5 测试、审计与原始文件

原版四旋翼测试应从仓库根目录运行；有些测试通过相对 `tools/` 路径加载转换器。临时目录选可写的新路径：

```bash
reproduction/run.sh python -m pytest -q -p no:cacheprovider \
  tests/test_quadrotor_tracking.py tests/test_configs.py -k quadrotor \
  --basetemp /tmp/ndm-quadrotor-tests
```

历史测试记录为原版 24 passed、54 deselected，GPU 项实际执行而非 skip；记录器、汇总和审计测试另有 49 passed，合计 73。原版小规模测试会在 fixture 内用 identity 替换 compile、使用小 batch 和 Adam，因此不能单独证明完整 Muon+CUDA Graph+编译组合；上述 8 个完成的正式 run 提供了完整配方执行证据。

新分支 Docker 构建及迁移验收另见 [VALIDATION.md](VALIDATION.md)：这是 CPU 源码/归档/命令核验，不把跳过的 GPU 项算作通过，也没有重新训练或测量 GPU 性能。

历史独立 CPU 审计读取真实 checkpoint，核对原版关键源码内容 hash、完整命名参数与最终迭代、WM 13→6/12 与 policy 73→4 的实际权重形状、normalizer、Muon 状态，accurate 还检查 EMA；从 nominal NPZ 独立重算全部帧误差。扰动 256-world 完整轨迹上游未保存，只能核对原始 evaluator JSON、成功计数与元数据一致性，不能宣称独立重算所有扰动轨迹。新分支新增文档不会改变算法，故源码核验针对固定上游文件的内容，不要求当前文档分支 HEAD 等于上游 commit。

每个历史 run 保留 `metadata.json`、原始 stdout/stderr、`training/args.json`、`train_log.csv`、`last.pt`、按官方配置保留的 `ckpt_*.pt`、原版 `evaluation/metrics.json`、nominal rollout NPZ 与诊断指标。未完成 run 保留已有日志/checkpoint。协议、输入数据、原始证据包与图表均有 hash；本分支新增 Docker 镜像和离线核验结果另外记录，不覆写历史运行元数据。

计时也分开保存：`external_training_wall_s` 覆盖完整训练子进程的启动/import、初始化、warmup、编译、图捕获、更新与写盘；`official_wall_time_s` 读取上游 checkpoint 时钟，从 warmup 后开始，保存时在该次 checkpoint 序列化前取值。构建/启动 Docker、下载、来源 probe 与独立评估不算训练时间；评估开销单列，首个失败启动成本也另列。不能将某一个字段称为含所有准备和失败尝试的总成本。

## 9. 如何阅读这些结果

官方 NDM 四旋翼链路是闭环的：公开位姿提供目标，明确的 MuJoCo domain 产生在线监督数据，WM 提供可微转移，actor 学跟踪控制，SM 的 critic 估计未来回报，最终在原物理环境检验控制表现。本分支可以独立保存、核验和复跑这些结果。

对**当前无人机位置跟踪任务**，已有官方和本机结果让 SuperTrack 更适合作为首先复跑的基线：最终位置误差更小，本机单 seed 达标样本更少，当前完整配方训练耗时也更短。SM 的姿态/角速度误差略低，critic 机制可以在有限想象 horizon 外补价值，但本次没有做短 horizon 控制实验，不能直接推断该机制在这里有多大提升。

已完成数据支持 accurate seed 0 的官网精度复现，以及本任务 fast seed 0 中 ST 更早达到给定真实样本阈值；它不支持“SM 因为有 critic 就一定更省样本”、不支持“WM 替代后端到端训练提速十几倍”，也不支持“加速度模型必然优于增量模型”。要回答这些因果问题，需要固定数据、actor 目标、优化器与预算后只改一个因素；本次按要求不追加这些实验。
