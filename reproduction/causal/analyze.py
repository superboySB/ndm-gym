"""Verify paired interventions and independently recompute saved flight metrics.

No GPU, fitting, checkpoint selection or missing-cell imputation is performed.
Run with the same Docker runtime: python -m reproduction.causal.analyze.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ndm_gym.tasks.quadrotor_tracking import RewardCfg

from .protocol import SAMPLE_BUDGETS, SEEDS, file_hash, state_hash, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def stats(values):
    defined = [float(v) for v in values if v is not None]
    require(all(math.isfinite(v) for v in defined), "Non-finite metric in a completed run")
    return {"values": values, "defined_runs": len(defined),
            "mean": statistics.mean(defined) if defined else None,
            "sample_sd": statistics.stdev(defined) if len(defined) > 1 else None}


def flight_evidence(directory, reported):
    """Recompute the official successful-flight distance mean from every world."""
    path = directory / "evaluation.npz"
    with np.load(path, allow_pickle=False) as raw:
        distances = raw["position_distance_m"].astype(np.float64)
        success = raw["success"].astype(bool)
        until = raw["until_step"].astype(np.float64)
        initial = raw["initial_states"]
        require(distances.ndim == 2 and distances.shape[1] == success.size == until.size,
                f"Invalid saved flight dimensions: {directory}")
        require(distances.shape[0] == 1735, f"Incomplete ellipse flight: {directory}")
        require(np.isfinite(distances).all() and (distances >= 0).all(), f"Invalid distances: {directory}")
        # The frozen task uses the default 1 m position termination. Ignore
        # initial perturbations, as the simulator first checks after step 1.
        ended = distances[1:] > RewardCfg().term_pos
        failed = ended.any(axis=0)
        reconstructed_until = np.where(failed, ended.argmax(axis=0) + 1, distances.shape[0] - 1)
        require(np.array_equal(success, ~failed) and np.array_equal(until, reconstructed_until),
                f"Saved success/survival disagree with position termination: {directory}")
        recomputed = {
            "success_rate": float(success.mean()),
            "flown_s": float(until.mean() * float(raw["control_dt"])),
            "pos_mm_success_only": float(distances[:, success].mean() * 1000) if success.any() else None,
            "pos_mm_all_rollouts": float(distances.mean() * 1000),
        }
        initial_hash = state_hash({"s0": torch.from_numpy(initial)})
        require(initial_hash == reported["initial_states_sha256"], f"Initial-state hash mismatch: {directory}")
    for key, value in recomputed.items():
        saved = reported[key]
        require((value is None and saved is None) or
                (value is not None and saved is not None and math.isclose(value, saved, rel_tol=3e-6, abs_tol=3e-5)),
                f"Independent metric mismatch for {key}: {directory}: {value} != {saved}")
    return {"file": str(path), "sha256": file_hash(path), "recomputed": recomputed,
            "initial_states_sha256": initial_hash, "worlds": success.size, "frames": distances.shape[0],
            "success_and_survival_reconstructed_from_distances": True}


def collect_fixed(root):
    models, actors, evidence = {}, {}, []
    for directory in sorted((root / "fixed/wm").glob("s*/n*/*")):
        config, metrics = read(directory / "config.json"), read(directory / "metrics.json")
        key = config["seed"], config["samples"], config["kind"]
        require(key not in models and config["stage"] == "wm", f"Duplicate or invalid WM cell {key}")
        require(config["seed"] in SEEDS and config["samples"] in SAMPLE_BUDGETS, f"Unexpected cell {key}")
        models[key] = {"directory": str(directory), "config": config, "metrics": metrics}
    for directory in sorted((root / "fixed/actor").glob("s*/n*/*/*")):
        config, metrics = read(directory / "config.json"), read(directory / "metrics.json")
        key = config["seed"], config["samples"], config["kind"], config["critic"]
        require(key not in actors and config["stage"] == "actor", f"Duplicate or invalid actor cell {key}")
        require(metrics["actor_updates"] == config["controls"]["actor_updates"], f"Incomplete actor budget: {key}")
        require(metrics["frozen_wm_sha256"] == config["hashes"]["frozen_wm"], f"Frozen WM changed: {key}")
        raw = flight_evidence(directory, metrics["policy"])
        evidence.append(raw)
        actors[key] = {"directory": str(directory), "config": config, "metrics": metrics}
    expected_models = {(s, n, k) for s in SEEDS for n in SAMPLE_BUDGETS for k in ("accel", "increment")}
    expected_actors = {(*key, critic) for key in expected_models for critic in ("off", "on")}
    require(set(models) == expected_models, f"Missing or unexpected WM cells: {set(models) ^ expected_models}")
    require(set(actors) == expected_actors, f"Missing or unexpected actor cells: {set(actors) ^ expected_actors}")
    all_controls = [cell["config"]["controls"] for cell in (*models.values(), *actors.values())]
    require(all(x == all_controls[0] for x in all_controls), "Optimization controls differ between formal cells")
    data_hashes, dataset_verification = {}, {}
    for seed in SEEDS:
        initial_evaluation = {actors[seed, n, k, c]["metrics"]["policy"]["initial_states_sha256"]
                              for n in SAMPLE_BUDGETS for k in ("accel", "increment") for c in ("off", "on")}
        require(len(initial_evaluation) == 1, f"Physical evaluation starts differ for seed {seed}")
        seed_datasets = {models[seed, n, k]["config"]["dataset_sha256"]
                         for n in SAMPLE_BUDGETS for k in ("accel", "increment")}
        require(len(seed_datasets) == 1, f"Paired dataset differs for seed {seed}")
        data_hashes[str(seed)] = next(iter(seed_datasets))
        local_dataset = root / "fixed/data" / f"seed{seed}.pt"
        if local_dataset.exists():
            require(file_hash(local_dataset) == data_hashes[str(seed)], f"Actual replay file differs for seed {seed}")
            dataset_verification[str(seed)] = "actual replay SHA-256 verified"
        else:
            dataset_verification[str(seed)] = "large replay absent; matching recorded hashes checked, use full local outputs for byte verification"
        for budget in SAMPLE_BUDGETS:
            pair = [models[seed, budget, kind] for kind in ("accel", "increment")]
            for name in ("wm_backbone_initial", "initial_pi", "wm_input_norm", "wm_error_norm", "wm_schedule"):
                require(pair[0]["config"]["hashes"][name] == pair[1]["config"]["hashes"][name],
                        f"Uncontrolled {name}: seed={seed} samples={budget}")
            require(pair[0]["metrics"]["schedule_sha256"] == pair[1]["metrics"]["schedule_sha256"],
                    "Holdout command schedule differs")
            for horizon in pair[0]["metrics"]["horizons"]:
                require(pair[0]["metrics"]["horizons"][horizon]["valid_worlds"] ==
                        pair[1]["metrics"]["horizons"][horizon]["valid_worlds"], "Holdout mask differs")
            for kind in ("accel", "increment"):
                off, on = [actors[seed, budget, kind, critic] for critic in ("off", "on")]
                for name in ("actor_initial", "actor_schedule", "frozen_wm"):
                    require(off["config"]["hashes"][name] == on["config"]["hashes"][name],
                            f"Uncontrolled {name}: seed={seed} samples={budget} kind={kind}")
                for cell in (off, on):
                    require(cell["config"]["hashes"]["frozen_wm"] == models[seed, budget, kind]["metrics"]["final_wm_sha256"],
                            "Actor did not use its paired fitted WM")
                    require(cell["config"]["hashes"]["actor_initial"] == models[seed, budget, kind]["config"]["hashes"]["initial_pi"],
                            "Actor did not use the shared initial policy and fitted normalizer")
    require(len(set(data_hashes.values())) == len(SEEDS), "Independent seeds have identical datasets")
    rows = []
    for (seed, samples, kind, critic), cell in sorted(actors.items()):
        policy = cell["metrics"]["policy"]
        rows.append({"seed": seed, "samples": samples, "kind": kind, "critic": critic,
                     "success_rate": policy["success_rate"], "position_mm": policy["pos_mm_success_only"],
                     "all_rollouts_position_mm": policy["pos_mm_all_rollouts"],
                     "flown_s": policy["flown_s"], "training_seconds": cell["metrics"]["training_wall_s"],
                     "target_reached": policy["success_rate"] >= .99 and policy["pos_mm_success_only"] is not None
                        and policy["pos_mm_success_only"] < 20})
    groups = []
    for samples in SAMPLE_BUDGETS:
        for kind in ("accel", "increment"):
            for critic in ("off", "on"):
                selected = [row for row in rows if (row["samples"], row["kind"], row["critic"]) == (samples, kind, critic)]
                groups.append({"samples": samples, "kind": kind, "critic": critic,
                               **{metric: stats([row[metric] for row in selected])
                                  for metric in ("success_rate", "position_mm", "flown_s")},
                               "target_reached_seeds": [row["seed"] for row in selected if row["target_reached"]]})
    thresholds = []
    for seed in SEEDS:
        for kind in ("accel", "increment"):
            for critic in ("off", "on"):
                passing = [row["samples"] for row in rows if (row["seed"], row["kind"], row["critic"]) == (seed, kind, critic)
                           and row["target_reached"]]
                thresholds.append({"seed": seed, "kind": kind, "critic": critic,
                                   "first_tested_passing_budget": min(passing) if passing else None,
                                   "censored_above": max(SAMPLE_BUDGETS) if not passing else None})
    prediction = []
    for samples in SAMPLE_BUDGETS:
        for kind in ("accel", "increment"):
            for horizon in (1, 8, 32, 64):
                cells = [models[seed, samples, kind]["metrics"]["horizons"][str(horizon)] for seed in SEEDS]
                prediction.append({"samples": samples, "kind": kind, "horizon": horizon,
                                   "position_mm": stats([None if cell["pos_m"] is None else cell["pos_m"] * 1000 for cell in cells]),
                                   "valid_worlds": [cell["valid_worlds"] for cell in cells]})
    paired_effects = []
    by_key = {(r["seed"], r["samples"], r["kind"], r["critic"]): r for r in rows}
    for samples in SAMPLE_BUDGETS:
        contrasts = [("critic on minus off", kind, [(by_key[s, samples, kind, "off"], by_key[s, samples, kind, "on"]) for s in SEEDS])
                     for kind in ("accel", "increment")]
        contrasts += [("increment minus accel", critic, [(by_key[s, samples, "accel", critic], by_key[s, samples, "increment", critic]) for s in SEEDS])
                      for critic in ("off", "on")]
        for contrast, condition, pairs in contrasts:
            paired_effects.append({"samples": samples, "contrast": contrast, "condition": condition,
                **{metric: stats([b[metric] - a[metric] if a[metric] is not None and b[metric] is not None else None
                                  for a, b in pairs]) for metric in ("success_rate", "position_mm", "flown_s")}})
    return {"controls": all_controls[0], "dataset_sha256_by_seed": data_hashes, "rows": rows,
            "groups": groups, "first_tested_passing_budgets": thresholds, "holdout_predictions": prediction,
            "paired_effects": paired_effects,
            "verification": {"paired_world_models": len(models), "paired_actor_runs": len(actors),
                             "independently_recomputed_flights": len(evidence), "flight_evidence": evidence,
                             "dataset_verification": dataset_verification,
                             "all_pairing_controls_passed": True}}


def display(value, digits=2):
    if value["mean"] is None:
        return "未定义"
    return f"{value['mean']:.{digits}f}±{value['sample_sd']:.{digits}f}" if value["sample_sd"] is not None else f"{value['mean']:.{digits}f}"


def report(fixed, out):
    lines = ["# 四旋翼受控后续实验", "", "3 个配对 seed；表中误差为均值±样本标准差。所有 actor 最终在真实 MuJoCo-Warp 中完成整段 flight 评估。",
             "固定行为策略产生的离线数据用于预算轴，行为策略原先的训练样本和模型准备成本另计；不能解释成从零在线训练的样本效率。", "",
             "## 固定真实数据：模型 × critic", "", "| 训练转移 | WM | critic | 位置 mm（仅成功轨迹） | 位置有效 seed 数 | 成功率 | 达标 seed 数 |",
             "|---:|---|---|---:|---:|---:|---:|"]
    for group in fixed["groups"]:
        lines.append(f"| {group['samples']:,} | {group['kind']} | {group['critic']} | {display(group['position_mm'])} | {group['position_mm']['defined_runs']}/3 | "
                     f"{display(group['success_rate'], 4)} | {len(group['target_reached_seeds'])}/3 |")
    lines += ["", "条件位置均值只统计有成功world的seed；JSON中的defined_runs给出分母，零成功的单次run保留null。",
              "达标指该数据档的最终策略成功率≥99%、成功轨迹位置均值<20 mm；不套用历史在线曲线的持续500 iteration规则。",
              "移除 critic 的处理包含关闭末端价值及其训练；共同的折扣 reward、H 与优化预算不变，有限窗口的 bootstrap 近似随该处理改变。", "",
              "## 配对处理效应", "", "成功率差为百分点，位置差为mm；位置差<0表示后一个处理更准，只使用两边都有成功world的配对。",
              "| 训练转移 | 处理差 | 固定条件 | 成功率差 pp | 位置差 mm | 位置有效配对数 |", "|---:|---|---|---:|---:|---:|"]
    for effect in fixed["paired_effects"]:
        success = {**effect["success_rate"], "mean": effect["success_rate"]["mean"] * 100,
                   "sample_sd": effect["success_rate"]["sample_sd"] * 100}
        lines.append(f"| {effect['samples']:,} | {effect['contrast']} | {effect['condition']} | {display(success)} | "
                     f"{display(effect['position_mm'])} | {effect['position_mm']['defined_runs']}/3 |")
    lines += ["",
              "## 固定数据的开环预测", "", "| 训练转移 | WM | 预测步数 | 位置预测误差 mm | 有效窗口数（各 seed） |",
              "|---:|---|---:|---:|---|"]
    for row in fixed["holdout_predictions"]:
        lines.append(f"| {row['samples']:,} | {row['kind']} | {row['horizon']} | {display(row['position_mm'])} | {row['valid_worlds']} |")
    lines += ["", "预测使用独立 holdout worlds 的同一命令窗口及 mask；这里的预测误差与上表的参考轨迹跟踪误差不同。", "",
              "所有36次物理评估都从保存的逐帧距离、逐 world 成功 mask 和存活步数独立重算；成对初始化、数据、normalizer、抽样日程及冻结WM hash均核验通过。", ""]
    (out / "causal_followup.md").write_text("\n".join(lines))


def plot(fixed, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    colors = {"accel": "#1875B4", "increment": "#DB7E20"}
    for kind in ("accel", "increment"):
        for critic in ("off", "on"):
            groups = [g for g in fixed["groups"] if g["kind"] == kind and g["critic"] == critic]
            x = [g["samples"] for g in groups]
            style = "-" if critic == "on" else "--"
            axes[0].errorbar(x, [g["position_mm"]["mean"] if g["position_mm"]["mean"] is not None else np.nan for g in groups],
                             yerr=[g["position_mm"]["sample_sd"] or 0 for g in groups], color=colors[kind], linestyle=style,
                             marker="o", capsize=3, label=f"{kind}, critic {critic}")
            for n, group in zip(x, groups, strict=True):
                if 0 < group["position_mm"]["defined_runs"] < len(SEEDS):
                    axes[0].annotate(f"n={group['position_mm']['defined_runs']}/3",
                                     (n, group["position_mm"]["mean"]),
                                     xytext=(-8, -12 if group["position_mm"]["mean"] > 350 else 7),
                                     textcoords="offset points", fontsize=7, ha="right", color=colors[kind])
            axes[1].plot(x, [g["success_rate"]["mean"] * 100 for g in groups], color=colors[kind], linestyle=style, marker="o")
        prediction = [r for r in fixed["holdout_predictions"] if r["samples"] == max(SAMPLE_BUDGETS) and r["kind"] == kind]
        axes[2].errorbar([r["horizon"] for r in prediction], [r["position_mm"]["mean"] for r in prediction],
                         yerr=[r["position_mm"]["sample_sd"] or 0 for r in prediction], color=colors[kind], marker="o", capsize=3, label=kind)
    for ax in axes[:2]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(SAMPLE_BUDGETS, [f"{n // 1024}k" for n in SAMPLE_BUDGETS])
        ax.set_xlabel("Fixed real-data budget (k = 1024 transitions)")
    axes[0].set_ylabel("Successful-flight mean position error (mm)")
    axes[0].set_title("Conditional error; n = seeds with successes")
    axes[0].axhline(20, color="gray", linestyle=":", linewidth=1)
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Full-flight success (%)")
    axes[1].set_ylim(-2, 102)
    axes[1].set_title("All evaluation worlds included")
    axes[2].set_xlabel("Open-loop prediction horizon (control steps)")
    axes[2].set_ylabel("Position prediction error (mm)")
    axes[2].set_title("Held-out commands; largest data budget")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    for extension in ("png", "svg"):
        fig.savefig(out / f"causal_followup.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/causal-20261211"))
    parser.add_argument("--out", type=Path, default=Path("reproduction/results"))
    args = parser.parse_args()
    fixed = collect_fixed(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json({"schema": "quadrotor-causal-analysis-v1", "fixed": fixed}, args.out / "causal_followup.json")
    with (args.out / "causal_followup.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fixed["rows"][0]))
        writer.writeheader()
        writer.writerows(fixed["rows"])
    report(fixed, args.out)
    plot(fixed, args.out)
    print(json.dumps(fixed["verification"], indent=2))


if __name__ == "__main__":
    main()
