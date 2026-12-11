"""CPU audit of backend pairs and independently reconstructed physical metrics.

  python -m reproduction.causal.analysis_backend --root outputs/causal-20261211 \
    --out reproduction/results/backend_summary

Default analysis requires all twelve formal runs. --allow-partial is intended
for progress reports and never turns missing cells into completed experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from .backend import clean_json, file_sha256, tree_sha256, write_json
from .backend_suite import MODES, SEEDS, preparation_record


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def statistics_of(values):
    defined = [float(x) for x in values if x is not None]
    require(all(math.isfinite(x) for x in defined), "non-finite completed metric")
    return {"values": values, "defined_runs": len(defined), "mean": statistics.mean(defined) if defined else None,
            "sample_sd": statistics.stdev(defined) if len(defined) > 1 else None}


def quat_to_matrix(q):
    """Independent NumPy wxyz conversion; evaluation state uses unit quaternions."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
                     2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
                     2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)), -1).reshape(q.shape[:-1] + (3, 3))


def assert_close(actual, reported, message, *, atol=2e-4, rtol=5e-6):
    require((actual is None and reported is None) or
            (actual is not None and reported is not None and math.isclose(actual, reported, abs_tol=atol, rel_tol=rtol)),
            f"{message}: independently recomputed {actual}, reported {reported}")


def verify_compact_flight(path: Path, reported: dict):
    require(path.is_file(), f"missing compact physical trajectory: {path}")
    require(file_sha256(path) == reported["compact_trajectory_sha256"], f"compact trajectory hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as raw:
        distances = raw["position_distance_m"].astype(np.float64)
        require(distances.ndim == 2 and np.isfinite(distances).all() and (distances >= 0).all(), f"invalid distances: {path}")
        frames, worlds = distances.shape
        ended = distances[1:] > float(raw["termination_position_m"])
        failed = ended.any(axis=0)
        until = np.where(failed, ended.argmax(axis=0) + 1, frames - 1)
        require(np.array_equal(~failed, raw["success"]) and np.array_equal(until, raw["until_step"]),
                f"compact success/survival disagree with distances: {path}")
        initial_hash = tree_sha256(torch.from_numpy(raw["initial_states"]))
        require(initial_hash == reported["initial_state_sha256"], f"compact initial-state hash mismatch: {path}")
        dt = float(raw["control_dt"])
        ok = ~failed
        settled = distances[round(1 / dt):, ok]
        values = {"worlds": worlds, "successes": int(ok.sum()), "success_rate": float(ok.mean()),
                  "flown_s": float(until.mean() * dt),
                  "pos_mm": float(distances[:, ok].mean() * 1000) if ok.any() else None,
                  "all_worlds_pos_mm": float(distances.mean() * 1000),
                  "pos_max_mm": float(settled.max() * 1000) if settled.size else None}
        for key, value in values.items():
            assert_close(value, reported[key], f"{key}: {path}")
    return {"file": str(path), "sha256": file_sha256(path), "frames": frames, "worlds": worlds,
            "initial_state_sha256": initial_hash, "recomputed": values,
            "verification_level": "compact saved distances; position/success/survival reconstructed; raw-state hash retained",
            "raw_full_trajectory_sha256": reported["trajectory_sha256"]}


def verify_flight(path: Path, reported: dict):
    """Recompute distance, orientation, velocity, failure and survival from states."""
    require(path.is_file(), f"missing physical trajectory: {path}")
    require(file_sha256(path) == reported["trajectory_sha256"], f"trajectory hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as saved:
        state = saved["state"]
        require(state.ndim == 3 and state.shape[-1] == 13, f"invalid physical state shape: {path}")
        require(np.isfinite(state).all(), f"non-finite physical state: {path}")
        frames, worlds = state.shape[:2]
        refs = {k: saved["reference_" + k].astype(np.float64) for k in ("p", "R", "v", "w")}
        require(all(value.shape[0] == frames for value in refs.values()), f"reference/state length mismatch: {path}")
        pos = np.linalg.norm(state[:, :, :3].astype(np.float64) - refs["p"][:, None], axis=-1)
        vel = np.linalg.norm(state[:, :, 7:10].astype(np.float64) - refs["v"][:, None], axis=-1)
        ang = np.linalg.norm(state[:, :, 10:13].astype(np.float64) - refs["w"][:, None], axis=-1)
        matrices = quat_to_matrix(state[:, :, 3:7])
        cosine = np.clip(((matrices * refs["R"][:, None]).sum(axis=(-1, -2)) - 1) / 2, -1 + 1e-6, 1 - 1e-6)
        rot = np.arccos(cosine)
        errors = {"pos": pos, "rot": rot, "vel": vel, "ang": ang}
        largest_differences = {}
        for key, value in errors.items():
            stored = saved[key + "_error"]
            largest_differences[key] = float(np.abs(value - stored).max())
            atol = 5e-4 if key == "rot" else 2e-6
            require(np.allclose(value, stored, rtol=5e-5, atol=atol), f"saved per-world {key} distances disagree with states: {path}")
        threshold = float(saved["termination_position_m"])
        ended = pos[1:] > threshold
        failed = ended.any(axis=0)
        until = np.where(failed, ended.argmax(axis=0) + 1, frames - 1)
        # CTBR commands are bounded and all saved physical states are finite. If
        # a non-finite fallback ever caused failure, this audit deliberately
        # reports the missing raw evidence instead of guessing its cause.
        require(np.array_equal(failed, saved["failed"]), f"failure mask cannot be independently reconstructed: {path}")
        require(np.array_equal(until, saved["until"]), f"survival step cannot be independently reconstructed: {path}")
        initial_hash = tree_sha256(torch.from_numpy(state[0]))
        require(initial_hash == reported["initial_state_sha256"], f"evaluation initial-state hash mismatch: {path}")
        dt = float(saved["control_dt"])
        ok = ~failed
        values = {"worlds": worlds, "successes": int(ok.sum()), "success_rate": float(ok.mean()), "flown_s": float(until.mean() * dt)}
        for key, value in errors.items():
            scale = 1000 if key == "pos" else 180 / math.pi if key == "rot" else 1
            name = {"pos": "pos_mm", "rot": "rot_deg", "vel": "vel_m_s", "ang": "ang_rad_s"}[key]
            values[name] = float(value[:, ok].mean() * scale) if ok.any() else None
            values["all_worlds_" + name] = float(value.mean() * scale)
        settled = pos[round(1 / dt):, ok]
        values["pos_max_mm"] = float(settled.max() * 1000) if settled.size else None
        for key, value in values.items():
            assert_close(value, reported[key], f"{key}: {path}", atol=.01 if "rot_deg" in key else 2e-4)
    return {"file": str(path), "sha256": file_sha256(path), "frames": frames, "worlds": worlds,
            "initial_state_sha256": initial_hash, "recomputed": values,
            "verification_level": "raw states; position/orientation/velocity/failure/survival independently reconstructed",
            "max_absolute_saved_distance_disagreement": largest_differences}


def verify_run(directory: Path):
    protocol, initial, metrics = (read(directory / name) for name in ("protocol.json", "initial.json", "metrics.json"))
    args = protocol["arguments"]
    identity = args["seed"], args["mode"], args["backend"]
    for key in ("seed", "mode", "backend", "iterations"):
        require(metrics[key] == args[key], f"run identity/budget mismatch {directory}: {key}")
    require(metrics["all_requested_updates_executed"], f"optimizer skipped requested updates: {directory}")
    require(metrics["optimizer_executed_step_counts"] == {
        "pi": [args["iterations"] - args["wm_only_iters"]], "wm": [args["iterations"] * args["wm_batches"]]},
        f"observed optimizer counts differ: {directory}")
    require(metrics["collector_observed_transitions"] == (args["warmup_steps"] + args["iterations"]) * args["num_envs"],
            f"collector counter mismatch: {directory}")
    require(metrics["initial_learner_component_sha256"] == initial["learner_component_sha256"], f"initial learner changed in record: {directory}")
    require(metrics["initial_physical_state_sha256"] == initial["physical_initial_state_sha256"], f"initial physical state changed in record: {directory}")
    require(metrics["frozen_simulator_wm_final_sha256"] == initial["simulator_wm_sha256"], f"frozen teacher changed: {directory}")
    require(file_sha256(directory / "last.pt") == metrics["final_checkpoint_sha256"], f"checkpoint file hash mismatch: {directory}")
    # Counter/checkpoint values are independently read, rather than trusted only from JSON.
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    actual = {key: tree_sha256(checkpoint[key]) for key in metrics["final_learner_component_sha256"]}
    require(actual == metrics["final_learner_component_sha256"], f"final learner hash mismatch: {directory}")
    require(checkpoint["iteration"] == args["iterations"], f"checkpoint iteration mismatch: {directory}")
    evidence, evaluation = [], read(directory / "evaluations.json")["evaluations"]
    for iteration, flights in evaluation.items():
        for start, reported in flights.items():
            path = directory / f"evaluation_{int(iteration):06d}" / f"flight_start_{start}.npz"
            verified = verify_flight(path, reported) if path.is_file() else verify_compact_flight(path.with_name(path.stem + "_compact.npz"), reported)
            evidence.append({"iteration": int(iteration), "flight_start": start, **verified})
    require(str(args["iterations"]) in evaluation, f"missing final physical evaluation: {directory}")
    require(evaluation[str(args["iterations"])] == metrics["final_evaluation"], f"final evaluation record differs: {directory}")
    phases = list(csv.DictReader((directory / "phases.csv").open()))
    require(len(phases) == args["iterations"], f"phase rows do not cover full budget: {directory}")
    require([int(row["iteration"]) for row in phases] == list(range(1, args["iterations"] + 1)), f"phase iteration grid invalid: {directory}")
    for key, total in metrics["timing"]["phases"].items():
        assert_close(sum(float(row[key]) for row in phases), total, f"phase sum {key}: {directory}", atol=1e-7)
    record_path = directory.parents[2] / "commands" / f"{args['mode']}-s{args['seed']}-{args['backend']}.json"
    record = read(record_path) if record_path.exists() else None
    if record is not None:
        require(record["status"] == "complete" and record["returncode"] == 0, f"command not complete: {record_path}")
        require(record["metrics_sha256"] == file_sha256(directory / "metrics.json"), f"command metric hash mismatch: {record_path}")
    forward_path = directory / "forward.json"
    forward = read(forward_path) if forward_path.exists() else None
    if forward:
        paths = forward["paths"]
        ratio = paths["learned"]["median_world_steps_per_second"] / paths["physics"]["median_world_steps_per_second"]
        assert_close(ratio, forward["forward_only_speedup"], f"forward ratio differs: {directory}")
    return {"directory": str(directory), "identity": identity, "protocol": protocol, "initial": initial,
            "metrics": metrics, "flight_evidence": evidence, "evaluation": evaluation, "command_record": record, "forward": forward}


def controls_without_destination(protocol):
    return {key: value for key, value in protocol["arguments"].items() if key not in ("backend", "out")}


def first_tested_pass(run):
    for point in run["metrics"]["evaluation_points"]:
        flights = run["evaluation"][str(point["iteration"])]
        if all(row["success_rate"] >= .99 and row["pos_mm"] is not None and row["pos_mm"] < 20 for row in flights.values()):
            return point
    return None


def equal_npz_values(left: Path, right: Path):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        return set(a.files) == set(b.files) and all(np.array_equal(a[key], b[key]) for key in a.files)


def verify_pair(physics, learned):
    p, l = physics["metrics"], learned["metrics"]
    seed, mode, _ = physics["identity"]
    require(controls_without_destination(physics["protocol"]) == controls_without_destination(learned["protocol"]),
            f"paired training controls differ seed={seed} mode={mode}")
    for key in ("ckpt_sha256", "dataset_sha256", "source_sha256"):
        require(physics["protocol"][key] == learned["protocol"][key], f"paired {key} differs seed={seed} mode={mode}")
    for key in ("initial_learner_component_sha256", "initial_physical_state_sha256", "training_rng_initial_sha256"):
        require(p[key] == l[key], f"paired {key} differs seed={seed} mode={mode}")
    for key in ("gpu", "gpu_uuid", "torch"):
        require(physics["initial"][key] == learned["initial"][key], f"paired timing device/runtime differs: {key} seed={seed} mode={mode}")
    for iteration in physics["evaluation"]:
        require(iteration in learned["evaluation"], f"evaluation grid differs seed={seed} mode={mode}")
        for start, flight in physics["evaluation"][iteration].items():
            other = learned["evaluation"][iteration][start]
            require(flight["initial_state_sha256"] == other["initial_state_sha256"], f"physical evaluation starts differ seed={seed} mode={mode}")
    if mode == "fixed":
        for key in ("final_learner_component_sha256", "training_rng_final_sha256"):
            require(p[key] == l[key], f"fixed replay produced unequal {key}, so timing attribution is invalid: seed={seed}")
        left = {(item["iteration"], item["flight_start"]): item for item in physics["flight_evidence"]}
        right = {(item["iteration"], item["flight_start"]): item for item in learned["flight_evidence"]}
        require(left.keys() == right.keys(), f"fixed evaluation grids differ seed={seed}")
        for key in left:
            require(equal_npz_values(Path(left[key]["file"]), Path(right[key]["file"])),
                    f"fixed-data paired physical trajectory differs seed={seed} at {key}")
    pt, lt = p["timing"], l["timing"]
    prep = pt["shared_initial_wm_preparation_seconds"]
    require(prep == lt["shared_initial_wm_preparation_seconds"], f"preparation assignment differs seed={seed} mode={mode}")
    steady_p = sum(pt["steady_second_half_mean_seconds_per_iteration"].values())
    steady_l = sum(lt["steady_second_half_mean_seconds_per_iteration"].values())
    pp, lp = first_tested_pass(physics), first_tested_pass(learned)
    final_p, final_l = list(p["final_evaluation"].values()), list(l["final_evaluation"].values())
    require(len(final_p) == len(final_l) == 1, "current formal backend report expects one flight")
    return {"seed": seed, "mode": mode, "gpu": physics["initial"]["gpu"], "gpu_uuid": physics["initial"]["gpu_uuid"],
            "physics_training_seconds": pt["training_seconds"], "learned_training_seconds": lt["training_seconds"],
            "training_speedup": pt["training_seconds"] / lt["training_seconds"],
            "steady_iteration_speedup": steady_p / steady_l,
            "collection_speedup": pt["phases"]["collect_seconds"] / lt["phases"]["collect_seconds"],
            "training_plus_preparation_speedup": ((pt["training_seconds"] + prep) / (lt["training_seconds"] + prep)) if prep is not None else None,
            "amortized_speedups": {str(n): None if prep is None else (pt["training_seconds"] + prep / n) / (lt["training_seconds"] + prep / n)
                                   for n in (1, 3, 10, 100)},
            "physics_final_quality": final_p[0], "learned_final_quality": final_l[0],
            "physics_first_tested_pass": pp, "learned_first_tested_pass": lp,
            "first_tested_threshold_speedup": pp["training_seconds"] / lp["training_seconds"] if pp and lp else None,
            "fixed_replay_hash_and_trajectory_equality": mode == "fixed"}


def analyze(root: Path, allow_partial=False):
    root = Path(root)
    runs = {}
    for mode in MODES:
        for seed in SEEDS:
            for arm in ("physics", "learned"):
                directory = root / "backend" / mode / f"seed{seed}" / arm
                if (directory / "metrics.json").is_file():
                    record_path = root / "backend/commands" / f"{mode}-s{seed}-{arm}.json"
                    if allow_partial and record_path.is_file() and read(record_path).get("status") == "running":
                        continue  # The other shard may be between child completion and recorder flush.
                    runs[seed, mode, arm] = verify_run(directory)
    expected = {(seed, mode, arm) for seed in SEEDS for mode in MODES for arm in ("physics", "learned")}
    missing = sorted(expected - runs.keys())
    require(allow_partial or not missing, f"missing formal backend runs: {missing}")
    pairs = []
    for seed in SEEDS:
        for mode in MODES:
            if (seed, mode, "physics") in runs and (seed, mode, "learned") in runs:
                pairs.append(verify_pair(runs[seed, mode, "physics"], runs[seed, mode, "learned"]))
    rows, evidence = [], []
    for (seed, mode, arm), run in sorted(runs.items()):
        metrics = run["metrics"]
        quality = list(metrics["final_evaluation"].values())[0]
        timing = metrics["timing"]
        rows.append({"seed": seed, "mode": mode, "backend": arm, "gpu": run["initial"]["gpu"],
                     "training_seconds": timing["training_seconds"],
                     "subprocess_seconds_including_forward_evaluations": run["command_record"]["subprocess_wall_s"] if run["command_record"] else None,
                     "training_plus_preparation_seconds": timing["training_plus_preparation_seconds"],
                     "collection_seconds": timing["phases"]["collect_seconds"], "wm_seconds": timing["phases"]["wm_seconds"],
                     "policy_seconds": timing["phases"]["policy_seconds"],
                     "forward_only_speedup": run["forward"]["forward_only_speedup"] if run["forward"] else None,
                     "success_rate": quality["success_rate"], "position_mm_success_only": quality["pos_mm"],
                     "all_worlds_position_mm": quality["all_worlds_pos_mm"], "flown_s": quality["flown_s"],
                     "physical_training_transitions": metrics["physical_training_transitions"],
                     "all_requested_updates_executed": metrics["all_requested_updates_executed"]})
        evidence.extend({"seed": seed, "mode": mode, "backend": arm, **item} for item in run["flight_evidence"])
    grouped = []
    for mode in MODES:
        selected = [pair for pair in pairs if pair["mode"] == mode]
        grouped.append({"mode": mode, "pairs": len(selected), **{key: statistics_of([pair[key] for pair in selected])
                         for key in ("training_speedup", "steady_iteration_speedup", "collection_speedup",
                                     "training_plus_preparation_speedup", "first_tested_threshold_speedup")}})
    prep = None
    if runs:
        first = next(iter(runs.values()))
        checkpoint_path = root / "preparation/training/last.pt"
        # Read the same provenance record once more during local offline audit.
        if checkpoint_path.is_file():
            prep = preparation_record(root, None, checkpoint_path)
            initial_wm = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["wm"]
            initial_wm_hash = tree_sha256(initial_wm)
            for run in runs.values():
                require(run["protocol"]["ckpt_sha256"] == file_sha256(checkpoint_path),
                        "run did not use the measured shared preparation checkpoint")
                require(run["initial"]["simulator_wm_sha256"] == initial_wm_hash and
                        run["initial"]["learner_component_sha256"]["wm"] == initial_wm_hash,
                        "initial simulator/training WM differs from measured preparation checkpoint")
                require(run["metrics"]["timing"]["shared_initial_wm_preparation_seconds"] == prep["external_training_wall_s"],
                        "reported preparation cost differs from measured server record")
                names = [v for key, v in prep["device_fields"].items() if key.endswith("gpu_name")]
                if names:
                    require(run["initial"]["gpu"] in names, "preparation GPU model differs from backend GPU model")
    warmups = [read(path) for path in sorted((root / "backend").glob("cache-warmup-shard*.json"))]
    return {"schema": "ndm.backend.analysis.v1", "complete": not missing, "missing_runs": missing,
            "cache_condition": "warm compile caches after separately recorded same-shape per-GPU/mode/backend 4-iteration runs",
            "cache_warmup": {"shards": warmups, "total_subprocess_wall_s": sum(item["total_subprocess_wall_s"] for item in warmups),
                             "excluded_from_formal_means": True},
            "preparation": prep, "rows": rows, "pairs": pairs, "groups": grouped,
            "verification": {"completed_runs": len(runs), "completed_pairs": len(pairs),
                             "independently_reconstructed_flights": len(evidence), "flight_evidence": evidence,
                             "all_present_pair_checks_passed": True,
                             "fixed_pair_requirement": "identical initial/final learner and RNG hashes plus identical physical trajectory arrays"},
            "interpretation": ["Forward throughput, collection cost, steady iteration cost and recorded training wall are separate metrics.",
                "Fixed replay isolates backend computation: measured collections never alter learner inputs.",
                "Fixed-mode collection has an isolated CPU/CUDA RNG stream and synchronized save/restore overhead in both arms.",
                "Online replay uses backend-generated transitions; model bias is part of the intervention, and quality is evaluated in true physics.",
                "The same server-measured initial WM preparation cost is charged to both arms; online WM fitting remains in training time.",
                "Threshold crossings are the first tested final-checkpoint grid points, without a 500-iteration persistence claim.",
                "A faster online process with inferior physical quality does not establish a speedup to equal solution quality."]}


def format_number(value, digits=2):
    return "未定义" if value is None else f"{value:.{digits}f}"


def save_report(summary, prefix: Path):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write_json(prefix.with_suffix(".json"), summary)
    with prefix.with_suffix(".csv").open("w", newline="") as f:
        fields = list(summary["rows"][0]) if summary["rows"] else ["seed", "mode", "backend"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary["rows"])
    lines = ["# 物理与学习后端的受控计时", "", f"完成 {summary['verification']['completed_runs']}/12 次运行、{summary['verification']['completed_pairs']}/6 组配对；完整性：{summary['complete']}。",
             "每组配对固定同一张 GPU，两个后端顺序执行，先后次序交替。每GPU/模式/后端先做同shape四轮预热，单独记录费用，正式结果采用warm compile cache；缺失结果不补值。", "",
             "| 模式 | seed | 物理训练 s | 学习训练 s | 训练比 | 采集比 | 加共同准备费后 | 物理成功率 / mm | 学习成功率 / mm |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for pair in summary["pairs"]:
        p, l = pair["physics_final_quality"], pair["learned_final_quality"]
        lines.append(f"| {pair['mode']} | {pair['seed']} | {pair['physics_training_seconds']:.2f} | {pair['learned_training_seconds']:.2f} | "
                     f"{pair['training_speedup']:.3f}× | {pair['collection_speedup']:.3f}× | {format_number(pair['training_plus_preparation_speedup'], 3)}× | "
                     f"{p['success_rate']:.4f} / {format_number(p['pos_mm'])} | {l['success_rate']:.4f} / {format_number(l['pos_mm'])} |")
    lines += ["", "训练时钟包含记录入口开始后的导入、构建、编译、图捕获、预热、采集、WM拟合、actor更新、日志与checkpoint写盘；独立真实物理评估与forward benchmark单列。",
              "fixed 的采集结果不进入学习；最终learner、RNG及每个保存的物理评估轨迹必须逐项完全相同。online 使用各后端产生的transition，后端偏差会改变训练结果。",
              "位置误差只对完整成功的flight求均值；失败world仍计入成功率和存活时长。有完整state时独立重算距离/姿态/速度/失败与首次失败步数；压缩归档仅保留compact时，从逐帧距离重算位置/成功/存活，保留原fullstate文件hash并标明核验层级。",
              "forward的推理吞吐比与完整训练比单独保存，不能互换。共同初始WM的同服务器准备费用按1/3/10/100次复用给出摊销；未知费用保留未定义。",
              "首次达标只表示所测checkpoint网格中成功率≥99%、位置均值<20mm的首点，不表示连续500iteration达标。更快但真实控制质量下降，不构成同等质量训练加速。", ""]
    prefix.with_suffix(".md").write_text("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/causal-20261211"))
    p.add_argument("--out", type=Path, default=Path("reproduction/results/backend_summary"), help="file prefix for .json/.csv/.md")
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args(argv)
    summary = analyze(args.root, args.allow_partial)
    save_report(summary, args.out)
    print(json.dumps(clean_json({"complete": summary["complete"], "groups": summary["groups"],
                               "verification": {key: value for key, value in summary["verification"].items() if key != "flight_evidence"}}), indent=2))


if __name__ == "__main__":
    main()
