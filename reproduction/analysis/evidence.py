"""Unpack, verify and summarize archived official runs. CPU only; never train/evaluate."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tarfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reproduction"
EVIDENCE = REP / "evidence"
RESULTS = REP / "results"
PIN = "f74be5a8284c10dde2dbdd206acd974456430d71"
FLIGHT = "flight-01a-ellipse"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes(), parse_constant=lambda _: None)


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def relative(path):
    return str(Path(path).relative_to(ROOT))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relocate(value):
    """Resolve historical records by dataset name / stable archive anchors, never a host prefix."""
    path = Path(value)
    if path.name.endswith(".npz") and path.name.startswith("flight-"):
        return REP / "data/drone_racing" / path.name
    parts = path.parts
    for anchor, target in (("official_native", "native"), ("official_accurate", "accurate"),
                           ("official_sample_efficiency", "sample_efficiency"), ("official_wm", "world_model")):
        if anchor in parts:
            return EVIDENCE / target / Path(*parts[parts.index(anchor) + 1:])
    raise ValueError(f"Unsupported historical evidence anchor: {path.name}")


def manifest():
    return read(REP / "artifacts/manifest.json")


def unpack():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    index = manifest()
    for archive in index["archives"]:
        path = ROOT / archive["path"]
        require(sha(path) == archive["sha256"], f"Archive hash differs: {path.name}")
        with tarfile.open(path, "r:gz") as stream:
            for member in stream.getmembers():
                target = EVIDENCE / member.name
                require(not Path(member.name).is_absolute() and ".." not in Path(member.name).parts,
                        "Unsafe archive member")
                require(member.isdir() or member.isfile(), "Only directories and regular files allowed")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                entry = index["members"][member.name]
                if target.exists():
                    require(sha(target) == entry["sha256"], f"Existing evidence changed: {member.name}")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as source, target.open("xb") as output:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
    print(f"Unpacked {len(index['members'])} immutable evidence files")


def verify(checkpoints=True):
    index = manifest()
    for archive in index["archives"]:
        require(sha(ROOT / archive["path"]) == archive["sha256"], f"Archive changed: {archive['path']}")
    for name, row in index["members"].items():
        path = EVIDENCE / name
        require(path.is_file() and sha(path) == row["sha256"], f"Raw evidence changed: {name}")
    for name, row in index["data_files"].items():
        require(sha(ROOT / name) == row["sha256"], f"Dataset changed: {name}")
    for name, expected in index["upstream_source_sha256"].items():
        require(sha(ROOT / name) == expected, f"Pinned upstream source changed: {name}")
    runs, pending = collect_runs(checkpoints)
    curves = collect_curves(checkpoints)
    history = read(EVIDENCE / "native/experiment.json")["attempt_history"]
    require(len(history) == 1, "Startup-attempt history changed")
    failed_path = EVIDENCE / "native" / history[0]["metadata_json"]
    failed = read(failed_path)
    require(failed["status"] == "failed" and not (failed_path.parent / "training/last.pt").exists(),
            "Pre-training startup failure was lost or relabeled")
    interruption = read(EVIDENCE / "accurate/interruption.json")
    require(interruption["counts"] == {"completed": 2, "interrupted_by_user": 1, "cancelled_before_start": 3},
            "Accurate cancellation scope changed")
    stop = interruption["runs"][2]
    interrupted = EVIDENCE / "accurate" / stop["metadata_json"]
    require(sha(interrupted) == stop["metadata_sha256"], "Interrupted metadata hash differs")
    require(sha(interrupted.parent / "training/last.pt") == stop["checkpoint_sha256"], "Interrupted checkpoint hash differs")
    if checkpoints:
        import torch
        saved = torch.load(interrupted.parent / "training/last.pt", map_location="cpu", weights_only=False)
        require(saved["iteration"] == stop["last_saved_iteration"] == 4000, "Interrupted checkpoint iteration differs")
    report = {"status": "passed", "cpu_only": True, "upstream_commit": PIN,
              "verifier_sha256": sha(Path(__file__)), "archive_manifest_sha256": sha(REP / "artifacts/manifest.json"),
              "source_files": len(index["upstream_source_sha256"]), "archives": len(index["archives"]),
              "raw_files": len(index["members"]), "dataset_npz_files": len(list((REP / "data/drone_racing").glob("*.npz"))),
              "complete_native_fast_runs": sum(r["family"] == "native" for r in runs),
              "complete_accurate_runs": sum(r["family"] == "accurate" for r in runs),
              "checkpoint_curve_points": sum(len(r["points"]) for r in curves),
              "startup_failures_retained": len(history), "startup_failure_seconds": failed["external_training_wall_s"],
              "accurate_scope": interruption["counts"],
              "checkpoint_contents_checked": checkpoints,
              "nominal_trajectories": "Independently recomputed all-frame position RMSE from NPZ; includes post-termination frames.",
              "perturbed_evaluation_limit": "Raw official metrics/hash/args checked. Upstream saves only nominal trajectories, so 256-start errors cannot independently be reconstructed from per-world trajectories."}
    write(RESULTS / "verification.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return report


def checkpoint(path, args, iteration, wall=None):
    import torch
    torch.set_num_threads(2)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    require(obj["iteration"] == iteration and obj["args"] == args, f"Checkpoint identity differs: {relative(path)}")
    if obj.get("sim_steps") is not None:
        require(obj["sim_steps"] == iteration * args["num_envs"], "Saved simulator step count differs")
    out_dim = 6 if "supertrack" in args["config"] else 12
    require(tuple(obj["wm"]["net.0.weight"].shape) == (256, 13)
            and tuple(obj["wm"]["net.9.weight"].shape) == (out_dim, 256)
            and tuple(obj["pi"]["net.0.weight"].shape) == (512, 73)
            and tuple(obj["pi"]["net.6.weight"].shape) == (4, 128), "Official model architecture differs")
    # Upstream's lightweight retained curve checkpoints omit optimizer state and sim_steps.
    if path.name == "last.pt":
        require(set(obj["opt_wm"]) == {"muon", "adam"} and set(obj["opt_pi"]) == {"muon", "adam"},
                "Official Muon/Adam optimizer checkpoint differs")
    if wall is not None:
        require(math.isclose(obj["wall_time"], wall, rel_tol=1e-12), "Checkpoint clock differs")
    return obj


def collect_runs(checkpoints=False):
    import numpy as np
    runs, pending = [], []
    for family in ("native", "accurate"):
        plan = read(EVIDENCE / family / "experiment.json")
        for planned in plan["planned_runs"]:
            path = EVIDENCE / family / planned["metadata_json"]
            if not path.exists():
                pending.append({"family": family, **planned, "status": "cancelled_before_start"})
                continue
            meta = read(path)
            if meta["status"] != "complete":
                pending.append({"family": family, **planned, "status": "interrupted_by_user"})
                continue
            require(meta["source"]["commit"] == PIN and meta["official_recipe_unmodified"], "Official recipe/source changed")
            args = meta["official_args"]
            require(read(path.parent / "training/args.json") == args, "Saved args differ")
            require(sha(path.parent / "training/last.pt") == meta["official_checkpoint_sha256"], "Final checkpoint hash differs")
            require(sha(path.parent / "evaluation/metrics.json") == meta["official_metrics_sha256"], "Final evaluation hash differs")
            require(sha(relocate(meta["dataset"]["path"])) == meta["dataset"]["sha256"], "Training dataset differs")
            expected_iteration = 1500 if family == "native" else 6000
            metrics = read(path.parent / "evaluation/metrics.json")
            require(metrics == meta["official_evaluation"], "Metadata/raw evaluation differ")
            require(metrics["iteration"] == expected_iteration and metrics["num_envs"] == 256
                    and metrics["control_dt"] == .01
                    and metrics["model"] == {"inertia_scale": 1., "drag_scale": 1., "mass_scale": 1.}, "Official evaluation condition differs")
            require(meta["expected_official_args"] == args, "Official parser/saved arguments differ")
            if checkpoints:
                checkpoint(path.parent / "training/last.pt", args, expected_iteration, metrics["wall_time_s"])
            rollout = path.parent / "evaluation" / f"rollout_{FLIGHT}.npz"
            require(sha(rollout) == meta["nominal_rollout"]["rollout_sha256"], "Nominal rollout hash differs")
            with np.load(rollout) as data:
                # Official NPZ contains the complete 13D state, including any terminal frames.
                if "state" not in data or "reference_p" not in data:
                    raise ValueError(f"Unexpected nominal NPZ keys: {data.files}")
                require(data["state"].shape == (1735, 13) and data["reference_p"].shape == (1735, 3), "Nominal frame layout differs")
                distances = np.linalg.norm(data["state"][:, :3].astype(np.float64) - data["reference_p"].astype(np.float64), axis=-1)
                rmse = float(np.sqrt(np.mean(distances ** 2)))
            require(math.isclose(rmse, meta["nominal_rollout"]["position_rmse_m"], rel_tol=1e-6), "Nominal RMSE differs")
            runs.append({"family": family, "config": meta["config"], "flight": meta["flight"], "seed": meta["seed"],
                         "world_model": meta["upstream_model_kind"], "iteration": expected_iteration,
                         "external_training_seconds": meta["external_training_wall_s"],
                         "trainer_seconds": metrics["wall_time_s"], "policy": metrics["policy"],
                         "evaluation_seconds": meta["external_evaluation_wall_s"],
                         "nominal_rmse_mm": rmse * 1000, "args": portable_args(args),
                         "metadata": relative(path), "checkpoint": relative(path.parent / "training/last.pt")})
    require(len(runs) == 8, "Expected six fast and two accurate completed runs")
    identities = {(r["family"], r["config"], r["seed"]) for r in runs}
    expected = {("native", f"quadrotor-{n}-fast", s) for n in ("supertrack", "supermimic") for s in range(3)}
    expected |= {("accurate", f"quadrotor-{n}-accurate", 0) for n in ("supertrack", "supermimic")}
    require(identities == expected and len(identities) == len(runs), "Completed run grid differs or contains duplicates")
    return runs, pending


def portable_args(args):
    # Historical path fields stay in immutable raw evidence; derived display uses local paths.
    result = dict(args)
    for key in ("data_dir", "log_dir"):
        if key in result:
            result[key] = "reproduction/data/drone_racing" if key == "data_dir" else "outputs/reimplementation/<new-run>"
    if "motion_dir" in result:
        result["motion_dir"] = "data/lafan1_g1"  # inherited humanoid parser default; unused by quadrotor
    return result


def held_target(points):
    start = None
    first = None
    for point in points:
        policy = point["policy"]
        passed = policy["success_rate"] >= .99 and policy["pos_mm"] is not None and policy["pos_mm"] < 20
        if passed:
            first = first or point["iteration"]
            start = start or point
            if point["iteration"] - start["iteration"] >= 500:
                return {"first_pass_iteration": first, "start_iteration": start["iteration"],
                        "confirmation_iteration": point["iteration"],
                        "transitions_including_warmup": start["true_transitions_including_warmup"],
                        "confirmation_transitions": point["true_transitions_including_warmup"],
                        "position_mm_at_start": start["policy"]["pos_mm"],
                        "trainer_seconds_at_start": start["trainer_seconds"]}
        else:
            start = None
    return {"first_pass_iteration": first, "start_iteration": None}


def collect_curves(checkpoints=False):
    curves = []
    for name, seed_dir in (("supertrack", "seed0-r1"), ("supermimic", "seed0")):
        config = f"quadrotor-{name}-fast"
        original_path = EVIDENCE / "native" / config / FLIGHT / seed_dir / "metadata.json"
        original = read(original_path)
        args = original["official_args"]
        points = []
        for iteration in range(50, 1501, 50):
            directory = EVIDENCE / "sample_efficiency" / config / FLIGHT / "seed0" / f"iteration{iteration:06d}"
            record = read(directory / "metadata.json")
            metrics_path = directory / "evaluation/metrics.json"
            metrics = read(metrics_path)
            ckpt = relocate(record["checkpoint_path"])
            require(sha(ckpt) == record["checkpoint_sha256"] and sha(metrics_path) == record["metrics_sha256"]
                    and sha(original_path) == record["original_metadata_sha256"], "Curve source hashes differ")
            require(record["status"] == "complete" and record["metrics"] == metrics
                    and metrics["iteration"] == iteration and metrics["num_envs"] == 64
                    and metrics["control_dt"] == .01 and record["evaluation_seed"] == 0
                    and metrics["model"] == {"inertia_scale": 1., "drag_scale": 1., "mass_scale": 1.}, "Curve evaluation condition differs")
            require(record["physical_transitions_including_warmup"] == (iteration + 32) * 2048, "Sample count differs")
            if checkpoints:
                checkpoint(ckpt, args, iteration, metrics["wall_time_s"])
            points.append({"iteration": iteration, "true_transitions_excluding_warmup": iteration * 2048,
                           "true_transitions_including_warmup": (iteration + 32) * 2048,
                           "trainer_seconds": metrics["wall_time_s"], "policy": metrics["policy"],
                           "evaluation_seconds": record["external_evaluation_wall_s"], "metadata": relative(directory / "metadata.json")})
        curves.append({"config": config, "seed": 0, "points": points, "target": held_target(points),
                       "wm_replay_windows": 1500 * args["wm_batches"] * args["wm_batch"],
                       "wm_replay_transition_slots": 1500 * args["wm_batches"] * args["wm_batch"] * args["wm_window"],
                       "imagined_start_slots": (1500 - args["wm_only_iters"]) * args["pi_batch"],
                       "imagined_transition_slots": (1500 - args["wm_only_iters"]) * args["pi_batch"] * args["horizon"],
                       "extra_evaluation_seconds": sum(p["evaluation_seconds"] for p in points)})
    return curves


def stats(values):
    mean = statistics.mean(values)
    return f"{mean:.3f} ± {statistics.stdev(values):.3f}" if len(values) > 1 else f"{mean:.3f} (n=1)"


def save_md(name, lines):
    (RESULTS / name).write_text("\n".join(lines) + "\n")


def rebuild(plots=True):
    runs, pending = collect_runs()
    curves = collect_curves()
    wm = {name: read(EVIDENCE / "world_model" / f"{name}_seed0.json") for name in ("supertrack", "supermimic")}
    clean_wm = {name: {key: val for key, val in row.items() if key != "ckpt"} for name, row in wm.items()}
    summary = {"upstream_commit": PIN, "source_manifest": "reproduction/artifacts/manifest.json", "runs": runs,
               "cancelled_plan_status": pending, "sample_efficiency": curves, "world_model": clean_wm,
               "interpretation": "Existing original NDM quadrotor experiments only. No new training or GPU evaluation. Named recipes differ in multiple variables; not a causal world-model or critic ablation."}
    write(RESULTS / "summary.json", summary)
    limits = ["", "位置是成功完成的扰动飞行的平均欧氏误差，不是 RMSE；成功率以全部起点为分母。nominal RMSE 独立计算于无扰动单轨迹全部帧。",
              "训练墙钟含编译，trainer wall 与外部子进程计时起点不同；缓存状态已原样归档。设备 RTX 4070 Ti SUPER，不能用跨硬件耗时比宣称算法加速。",
              "", "所有表由本仓库原始归档重新生成：[机器数据](summary.json) · [哈希及 checkpoint 核验](verification.json)。"]
    for family, filename, title in (("native", "native_results.md", "官方 fast：六次既有训练"),
                                     ("accurate", "accurate_results.md", "官方 accurate：两次完成与取消范围")):
        subset = [row for row in runs if row["family"] == family]
        lines = [f"# {title}", "", "原版模型、算法、任务与命名配置，最后 checkpoint；评估 seed0、256 扰动起点、完整17.34秒 ellipse。", "",
                 "| config | seed | 迭代 | 外部训练 s | trainer s | 成功均值 mm | 成功率 | nominal RMSE mm |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in subset:
            lines.append(f"| {row['config']} | {row['seed']} | {row['iteration']} | {row['external_training_seconds']:.3f} | {row['trainer_seconds']:.3f} | {row['policy']['pos_mm']:.4f} | {100*row['policy']['success_rate']:.1f}% | {row['nominal_rmse_mm']:.4f} |")
        if family == "native":
            lines += ["", "| 配置，3 seeds | 外部训练 s，均值±样本SD | trainer s | 位置 mm |", "|---|---:|---:|---:|"]
            for config in sorted({r["config"] for r in subset}):
                group = [r for r in subset if r["config"] == config]
                lines.append(f"| {config} | {stats([r['external_training_seconds'] for r in group])} | {stats([r['trainer_seconds'] for r in group])} | {stats([r['policy']['pos_mm'] for r in group])} |")
            lines += ["", "SuperTrack seed0 首次容器用户名解析失败发生在第1次迭代前，耗时3.189秒；失败日志完整保留，修复USER/LOGNAME后使用seed0-r1。失败未当作额外训练seed或算法失败。"]
        else:
            lines += ["", "原先6项计划保留为2完成、1中断、3未启动即取消。ST seed1日志到5350，最后实际保存checkpoint4000；不进入最终性能均值。每方法只有seed0，不计算跨seed SD。"]
        save_md(filename, lines + limits)
    accurate = {r["config"]: r for r in runs if r["family"] == "accurate"}
    official = read(REP / "protocols/published_reference.json")
    comparison = ["# 与固定版本官网 ellipse 结果对照", "", "本机只复现每方法seed0；官网为seeds0–2均值±样本SD。两者均为6000迭代accurate、最后checkpoint、256起点、评估seed0。", "",
                  "| 方法 | 官网位置 mm | 本机 seed0 mm | 本机成功率 | 官网 trainer min | 本机 trainer min |", "|---|---:|---:|---:|---:|---:|"]
    for name in ("supertrack", "supermimic"):
        row = accurate[f"quadrotor-{name}-accurate"]
        ref = official["ellipse_accurate"][name]
        comparison.append(f"| {name} | {ref['position_mean_mm']:.2f} ± {ref['position_sample_sd_mm']:.2f} | {row['policy']['pos_mm']:.4f} | {100*row['policy']['success_rate']:.1f}% | {ref['trainer_mean_min']:.1f} ± {ref['trainer_sample_sd_min']:.1f} | {row['trainer_seconds']/60:.3f} |")
    comparison += ["", "单seed跟踪误差复现到官网数值量级，尚不能证明官网三seed稳定性或全部任务复现。官网A100 40GB SXM4，本机RTX4070TiSUPER；官网训练中评估，本机评估后置，不直接比较时间排名。",
                   "", "[固定版本官网表](" + official["url"] + ") · [可审计摘录](../protocols/published_reference.json) · [样本效率](sample_efficiency.md)"]
    save_md("official_comparison.md", comparison)
    sample = ["# 同真实环境数据预算：单seed样本效率", "", "只读既有fast seed0的30个checkpoint/方法；60个原版评估点，各64扰动起点、评估seed0。训练次数为0。事后探索，不加跨seed置信区间。", "",
              "![位置误差和成功率](sample_efficiency.svg)", "", "| iteration | 真实转移含warmup | ST位置 mm | SM位置 mm | ST成功 | SM成功 |", "|---:|---:|---:|---:|---:|---:|"]
    for i in (450, 500, 600, 650, 1500):
        a, b = [next(p for p in curve["points"] if p["iteration"] == i) for curve in curves]
        sample.append(f"| {i} | {a['true_transitions_including_warmup']:,} | {a['policy']['pos_mm']:.4f} | {b['policy']['pos_mm']:.4f} | {100*a['policy']['success_rate']:.1f}% | {100*b['policy']['success_rate']:.1f}% |")
    sample += ["", "达标沿用官方time_to阈值：成功率≥99%、成功轨迹位置均值<20mm，之后每个50迭代checkpoint持续通过500迭代；不插值。", "",
               "| 方法 | 首次通过 | 稳定窗口起点 | 确认迭代 | 起点真实转移 | 确认时真实转移 | 后置评估 s |", "|---|---:|---:|---:|---:|---:|---:|"]
    for curve in curves:
        t = curve["target"]
        sample.append(f"| {curve['config']} | {t['first_pass_iteration']} | {t['start_iteration']} | {t['confirmation_iteration']} | {t['transitions_including_warmup']:,} | {t['confirmation_transitions']:,} | {curve['extra_evaluation_seconds']:.2f} |")
    ratio = curves[1]["target"]["transitions_including_warmup"] / curves[0]["target"]["transitions_including_warmup"]
    sample += ["", f"此seed SM稳定窗口起点比ST多用{100*(ratio-1):.1f}%真实转移，没有显示SM样本效率更高。稳定窗口起点需要回看之后500迭代才能确认；不是可在起点在线停止的预算。两次原训练实际都到1500，含warmup各3,137,536转移。",
               "", "每次迭代2048个真实环境各走一步；32步warmup额外计入：真实转移=(iteration+32)×2048，重置不新增转移。replay重复抽样与WM想象不是真实环境数据。", "",
               "| 方法 | WM replay窗口 | replay转移槽位 | 想象起点槽位 | 想象转移槽位 |", "|---|---:|---:|---:|---:|"]
    for curve in curves:
        sample.append(f"| {curve['config']} | {curve['wm_replay_windows']:,} | {curve['wm_replay_transition_slots']:,} | {curve['imagined_start_slots']:,} | {curve['imagined_transition_slots']:,} |")
    sample += ["", "fast两者H64；ST pi/WM batch1024/1024，SM2048/2048且多critic。同真实数据预算并不同计算预算；这是完整named recipe比较，不能归因于单一critic、WM参数化或WM有无。零成功时位置未定义，图中留空，不补零。"]
    save_md("sample_efficiency.md", sample)
    lines = ["# 世界模型：既有seed0开环误差与吞吐", "", "固定官方speed_quadrotor、fast1500checkpoint，每模型一个seed；4096world、fp32、fused kernel。不是端到端训练计时，也不是固定数据的参数化消融。", "",
             "| 开环步数 | 秒 | 有效world | ST acceleration mm | SM increment mm |", "|---:|---:|---:|---:|---:|"]
    for horizon in (1, 8, 32, 64, 100):
        a, b = [wm[name]["open_loop"][str(horizon)] for name in ("supertrack", "supermimic")]
        lines.append(f"| {horizon} | {horizon*.01:.2f} | {a['worlds']} | {a['pos_mm']:.4f} | {b['pos_mm']:.4f} |")
    lines += ["", "每方法用自己策略的命令，mask排除终止片段；这是对真实状态的平均欧氏预测误差，不是参考跟踪误差或RMSE。ST单步更好，但100步更差。闭环每步重新获取真实观测，不能用开环误差替代控制精度。", "",
              "| 方法 | 物理 M world-step/s | 普通WM | 融合WM | 普通/物理 | 融合/物理 |", "|---|---:|---:|---:|---:|---:|"]
    for name, row in wm.items():
        lines.append(f"| {name} | {row['physics_steps_per_s']/1e6:.3f} | {row['ndm_fp32_steps_per_s']/1e6:.3f} | {row['copy_fp32_fused_kernel_steps_per_s']/1e6:.3f} | {row['ndm_fp32_speedup']:.2f}× | {row['copy_fp32_fused_kernel_speedup']:.2f}× |")
    lines += ["", "每步10ms控制、物理4子步；warmup50、5次各500步取中位数，warm_seconds0。共享桌面GPU不锁频。融合前向通过官方数值检查；不含采集、WM拟合、policy反传、critic更新。"]
    save_md("world_model.md", lines)
    if plots:
        plot(curves)
    print("Rebuilt five reports and summary.json from archived bytes; no experiments executed")


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "svg.hashsalt": "ndm-gym-reimplementation"})
    figure, (position, success) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), gridspec_kw={"height_ratios": [2.1, 1]})
    for curve, color in zip(curves, ("#1965b0", "#e67e22"), strict=True):
        name = "SuperTrack" if "supertrack" in curve["config"] else "SuperMimic"
        x = np.array([p["true_transitions_including_warmup"] for p in curve["points"]]) / 1e6
        y = [p["policy"]["pos_mm"] if p["policy"]["pos_mm"] is not None else np.nan for p in curve["points"]]
        position.plot(x, y, "o-", color=color, markersize=3.5, label=f"{name} (training seed 0)")
        success.plot(x, [100*p["policy"]["success_rate"] for p in curve["points"]], "o-", color=color, markersize=3.5)
        t = curve["target"]
        position.plot(t["transitions_including_warmup"]/1e6, t["position_mm_at_start"], "*", color=color, markersize=12)
    position.axhline(20, color="#555555", linestyle="--", label="Target: <20 mm and success >=99%")
    position.set(yscale="log", ylim=(4.5,550), ylabel="Successful-rollout mean position error [mm]",
                 title="Official ellipse: same true-environment data budget\n64 perturbed starts, eval seed 0; one training seed; no new training")
    position.legend(fontsize=9)
    success.axhline(99, color="#555555", linestyle="--")
    success.set(ylim=(-4,106), xlim=(0,3.25), ylabel="Success [%]", xlabel="True environment transitions including 32-step warmup [millions]")
    for ax in (position, success):
        ax.grid(color="#dddddd", linewidth=.6)
    figure.text(.13,.012,"Undefined errors when no rollout succeeds are gaps. Stars: start of a confirmed 500-iteration hold.",fontsize=8)
    figure.tight_layout(rect=(0,.035,1,1))
    for extension in ("svg", "png"):
        figure.savefig(RESULTS / f"sample_efficiency.{extension}", dpi=180,
                       metadata={"Date": None} if extension == "svg" else {"Software": "NDM Gym reproduction"})
        if extension == "svg":
            output = RESULTS / f"sample_efficiency.{extension}"
            output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    plt.close(figure)
    write(RESULTS / "plot_provenance.json", {"source": "reproduction/results/summary.json",
          "source_sha256": sha(RESULTS / "summary.json"), "plotter_sha256": sha(Path(__file__)),
          "matplotlib": matplotlib.__version__, "numpy": np.__version__,
          "definition": "Existing sixty official checkpoint evaluations only; no interpolation, new training or evaluation.",
          "outputs": [{"path": relative(RESULTS / f"sample_efficiency.{ext}"),
                       "sha256": sha(RESULTS / f"sample_efficiency.{ext}")} for ext in ("svg", "png")]})


def main():
    require(Path("/.dockerenv").exists(), "Run with reproduction/run.sh; Python belongs inside Docker")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("unpack", "verify", "rebuild", "all"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--hash-only", action="store_true", help="Skip CPU checkpoint deserialization; clearly recorded in verification.json")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command in ("unpack", "all"):
        unpack()
    if args.command in ("verify", "all"):
        verify(not args.hash_only)
    if args.command in ("rebuild", "all"):
        rebuild(not args.no_plots)


if __name__ == "__main__":
    main()
