"""Read-only derived cost ledger for the frozen backend experiments.

This file was added after training controls were frozen. It does not change
backend.py, backend_suite.py, budgets, source records, or original metrics.

  python -m reproduction.causal.backend_costs --root outputs/causal-20261211 \
    --out reproduction/results/backend_cost_ledger

Teacher training, fixed replay generation, each arm's measured cache warmup,
recorded training, physical evaluation and forward diagnostics remain separate.
The standalone comparison charges all required preparation to each alternative;
the three-seed group comparison charges reusable teacher/cache costs once.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from .backend import file_sha256, write_json

SEEDS, MODES, ARMS = (0, 1, 2), ("fixed", "online"), ("physics", "learned")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def positive(value, source):
    require(isinstance(value, (int, float)) and math.isfinite(value) and value > 0, f"invalid measured cost: {source}")
    return float(value)


def measured_command(path):
    value = read(path)
    require(value["status"] == "complete" and value["returncode"] == 0, f"incomplete command cost: {path}")
    return positive(value["subprocess_wall_s"], path)


def summary(values):
    return {"values": values, "mean": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None}


def build_ledger(root: Path, allow_partial=False):
    root = Path(root)
    prep_path = root / "preparation/preparation.json"
    prep = read(prep_path)
    require(prep["status"] == "complete" and prep["training_return_code"] == 0, "shared teacher preparation did not complete")
    teacher = positive(prep["external_training_wall_s"], prep_path)
    preparation_validation = positive(prep["external_evaluation_wall_s"], prep_path)
    warmups, provenance = {}, [{"path": str(prep_path), "sha256": file_sha256(prep_path)}]
    for path in sorted((root / "backend").glob("cache-warmup-shard*.json")):
        report = read(path)
        require(not report["skipped"], f"formal cache warmup was skipped: {path}")
        for item in report["warmups"]:
            key = item["mode"], item["backend"]
            require(key not in warmups, f"duplicate per-mode/backend cache warmup: {key}")
            record_path = root / "backend/commands" / f"{item['tag']}.json"
            seconds = measured_command(record_path)
            require(seconds == item["subprocess_wall_s"], f"cache warmup clocks disagree: {path}")
            warmups[key] = seconds
            provenance.append({"path": str(record_path), "sha256": file_sha256(record_path)})
        provenance.append({"path": str(path), "sha256": file_sha256(path)})

    rows, missing = [], []
    dataset_costs = {}
    for mode in MODES:
        for seed in SEEDS:
            for arm in ARMS:
                directory = root / "backend" / mode / f"seed{seed}" / arm
                command_path = root / "backend/commands" / f"{mode}-s{seed}-{arm}.json"
                if not (directory / "metrics.json").is_file() or not command_path.is_file() or read(command_path).get("status") != "complete":
                    missing.append([seed, mode, arm])
                    continue
                metrics = read(directory / "metrics.json")
                require(metrics["all_requested_updates_executed"], f"non-finite/skipped updates: {directory}")
                t = metrics["timing"]
                require(t["shared_initial_wm_preparation_seconds"] == teacher, f"original teacher cost differs: {directory}")
                training = positive(t["training_seconds"], directory / "metrics.json")
                subprocess_seconds = measured_command(command_path)
                evaluation = positive(t["independent_physical_evaluation_seconds"], directory / "metrics.json")
                forward = positive(t["forward_benchmark_seconds"], directory / "metrics.json")
                require(subprocess_seconds > evaluation + forward, f"diagnostic clocks exceed subprocess wall: {directory}")
                if mode == "fixed":
                    data_record = root / "commands" / f"collect-s{seed}.json"
                    data_seconds = measured_command(data_record)
                    dataset_costs[seed] = data_seconds
                    provenance.append({"path": str(data_record), "sha256": file_sha256(data_record)})
                else:
                    # The online learner uses its generated replay and checkpoint
                    # feature statistics, not the offline dataset's transitions.
                    data_seconds = 0.0
                require((mode, arm) in warmups, f"missing measured cache warmup: {mode}/{arm}")
                cache = warmups[mode, arm]
                base = teacher + data_seconds + cache
                external_without_diagnostics = subprocess_seconds - evaluation - forward
                rows.append({"seed": seed, "mode": mode, "backend": arm,
                    "teacher_training_seconds": teacher, "fixed_replay_generation_seconds": data_seconds,
                    "own_arm_cache_warmup_seconds": cache, "recorded_training_seconds": training,
                    "training_plus_teacher_only_seconds_original_metric": t["training_plus_preparation_seconds"],
                    "standalone_pipeline_without_diagnostics_seconds": base + training,
                    "subprocess_without_diagnostics_seconds": external_without_diagnostics,
                    "standalone_pipeline_full_subprocess_without_diagnostics_seconds": base + external_without_diagnostics,
                    "physical_evaluation_diagnostic_seconds": evaluation, "forward_diagnostic_seconds": forward,
                    "teacher_validation_diagnostic_seconds": preparation_validation,
                    "full_subprocess_seconds": subprocess_seconds,
                    "standalone_pipeline_including_diagnostics_seconds": base + subprocess_seconds + preparation_validation,
                    **{f"pipeline_preparation_amortized_over_{n}_seconds": training + base / n for n in (1, 3, 10, 100)}})
                provenance += [{"path": str(directory / "metrics.json"), "sha256": file_sha256(directory / "metrics.json")},
                               {"path": str(command_path), "sha256": file_sha256(command_path)}]
    require(allow_partial or not missing, f"missing formal costs: {missing}")
    lookup = {(row["seed"], row["mode"], row["backend"]): row for row in rows}
    pairs = []
    for seed in SEEDS:
        for mode in MODES:
            if not all((seed, mode, arm) in lookup for arm in ARMS):
                continue
            p, l = [lookup[seed, mode, arm] for arm in ARMS]
            fields = ("recorded_training_seconds", "standalone_pipeline_without_diagnostics_seconds",
                      "standalone_pipeline_full_subprocess_without_diagnostics_seconds", "standalone_pipeline_including_diagnostics_seconds")
            pairs.append({"seed": seed, "mode": mode, **{field.replace("_seconds", "_speedup"): p[field] / l[field] for field in fields},
                          "pipeline_amortized_speedups": {str(n): p[f"pipeline_preparation_amortized_over_{n}_seconds"] /
                                                                l[f"pipeline_preparation_amortized_over_{n}_seconds"] for n in (1, 3, 10, 100)}})
    groups = []
    for mode in MODES:
        selected = [pair for pair in pairs if pair["mode"] == mode]
        by_arm = {}
        for arm in ARMS:
            arm_rows = [row for row in rows if row["mode"] == mode and row["backend"] == arm]
            if len(arm_rows) == len(SEEDS):
                by_arm[arm] = {"teacher_once_seconds": teacher,
                    "all_seed_data_generation_seconds": sum(row["fixed_replay_generation_seconds"] for row in arm_rows),
                    "cache_warmup_once_seconds": warmups[mode, arm],
                    "recorded_training_sum_seconds": sum(row["recorded_training_seconds"] for row in arm_rows)}
                by_arm[arm]["three_seed_pipeline_without_diagnostics_seconds"] = sum(by_arm[arm].values())
        groups.append({"mode": mode, "pairs": len(selected),
            "standalone_pipeline_without_diagnostics_speedup": summary([pair["standalone_pipeline_without_diagnostics_speedup"] for pair in selected]),
            "standalone_pipeline_full_subprocess_without_diagnostics_speedup": summary([pair["standalone_pipeline_full_subprocess_without_diagnostics_speedup"] for pair in selected]),
            "three_seed_reuse": by_arm,
            "three_seed_reuse_pipeline_speedup": (by_arm["physics"]["three_seed_pipeline_without_diagnostics_seconds"] /
                                                   by_arm["learned"]["three_seed_pipeline_without_diagnostics_seconds"]) if len(by_arm) == 2 else None})
    # Actual study accounting counts shared teacher/data only once across both
    # alternatives. It is separate from comparing standalone alternative pipelines.
    actual_study = {"teacher_training_once_seconds": teacher,
                    "teacher_independent_validation_once_seconds": preparation_validation,
                    "fixed_dataset_generation_once_per_seed_seconds": sum(dataset_costs.values()),
                    "all_cache_warmup_subprocess_seconds": sum(warmups.values()),
                    "completed_formal_subprocess_seconds": sum(row["full_subprocess_seconds"] for row in rows)}
    actual_study["known_total_seconds"] = sum(actual_study.values())
    return {"schema": "ndm.backend.cost-ledger.v1", "script_sha256": file_sha256(Path(__file__)),
            "complete": not missing, "missing_runs": missing,
            "rows": rows, "pairs": pairs, "groups": groups, "actual_backend_study_spend": actual_study,
            "source_records": list({row["path"]: row for row in provenance}.values()),
            "definitions": ["Original training_plus_preparation_seconds includes teacher training only; it is not all preparation.",
                "Standalone pipeline = teacher training + fixed replay generation (fixed mode only) + own-arm cache warmup + recorded training.",
                "Fields containing without_diagnostics retain historical shorthand: they exclude separately timed formal 256-world physical evaluations and standalone forward benchmarks, not all diagnostic work. Pipeline fields retain the complete own-arm cache-warmup subprocess, including its iteration-0/4 one-world physical checks (about 6.3 seconds per arm); shared teacher validation is excluded unless explicitly included.",
                "Cache warmups are measured setup costs, excluded from formal training means; their arm order was not a separate causal timing experiment.",
                "Standalone pipeline costs are charged to each alternative; three-seed reuse counts teacher/cache once per alternative.",
                "Online mode uses checkpoint norms and generated transitions, so it is not charged offline replay generation.",
                "Formal 256-world physical evaluation, standalone forward benchmark and shared teacher validation are separately reported diagnostic costs; warmup-internal physical checks remain within the complete cache-warmup cost.",
                "Full subprocess companion fields include Python bootstrap and final reporting overhead absent from the recorded training boundary.",
                "Study-spend totals count unique shared preparation/data once and include teacher validation; they exclude image transport, staging, and the separate fixed-data factorial study.",
                "The deduplicated total is a sum of recorded training/subprocess clocks; it is neither parallel-study elapsed wall time nor exact GPU-occupied seconds.",
                "These are accounting ratios; equal physical solution quality must be checked separately in backend_summary."]}


def save_ledger(value, prefix: Path):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write_json(prefix.with_suffix(".json"), value)
    with prefix.with_suffix(".csv").open("w", newline="") as f:
        columns = list(value["rows"][0]) if value["rows"] else ["seed", "mode", "backend"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(value["rows"])
    lines = ["# 后端实验准备与诊断成本账本", "", "原始metrics的“训练+准备”只含teacher训练；以下另外加入固定replay生成（仅fixed）和本后端cache预热。原始文件及训练预算未改。", "",
             "JSON中含without_diagnostics的字段沿用历史简称：扣除的是单独计时的正式256world物理评估与独立forward，并非全部诊断工作。管线合计仍计入完整warmup子进程，包括iter0/4各1world物理校验（合计约6.3s/臂）；teacher质量验收另列，仅在明确含诊断的字段中加入。", "",
             "| 模式 | seed | 后端 | teacher s | replay生成 s | 本臂完整warmup s | 训练 s | 管线合计 s（不含正式诊断，含完整warmup） | 正式物理评估 s | 独立forward s |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in value["rows"]:
        lines.append(f"| {row['mode']} | {row['seed']} | {row['backend']} | {row['teacher_training_seconds']:.3f} | "
                     f"{row['fixed_replay_generation_seconds']:.3f} | {row['own_arm_cache_warmup_seconds']:.3f} | "
                     f"{row['recorded_training_seconds']:.3f} | {row['standalone_pipeline_without_diagnostics_seconds']:.3f} | "
                     f"{row['physical_evaluation_diagnostic_seconds']:.3f} | {row['forward_diagnostic_seconds']:.3f} |")
    lines += ["", "每pair将完整teacher/replay/本臂warmup记入两种可替代管线；另提供1/3/10/100次复用摊销，以及三seed共享一次teacher/cache的合计。",
              "实际研究资源支出另去重计算teacher、每seed数据及各warmup一次。cache预热费用属于本次执行账本，其先后次序未构成独立的速度消融。",
              "去重合计是各训练/子进程时钟的累计和，不是并行研究实际经过的总wall，也不是严格的GPU占用秒。",
              "正式256world物理评估、独立forward和teacher质量验收单列；warmup内的1world物理校验已包含在完整warmup费用中。镜像传输、staging及另一组固定数据WM/critic研究不在此账本中。更快但控制误差不同，仍不能称同精度训练加速。", ""]
    prefix.with_suffix(".md").write_text("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/causal-20261211"))
    p.add_argument("--out", type=Path, default=Path("reproduction/results/backend_cost_ledger"))
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args(argv)
    value = build_ledger(args.root, args.allow_partial)
    save_ledger(value, args.out)
    print(json.dumps({"complete": value["complete"], "groups": value["groups"], "actual_backend_study_spend": value["actual_backend_study_spend"]}, indent=2))


if __name__ == "__main__":
    main()
