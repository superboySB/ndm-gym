"""Read-only CPU audit of the prepared teacher and three fixed-data streams.

Writes only the requested local audit JSON. It does not simulate, train, or
change the fetched evidence. Run through reproduction/run.sh with NDM_GPU=none.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np
import torch

from reproduction.causal.protocol import Controls, DatasetReplay, SCHEMA, file_hash, state_hash
from reproduction.causal.training import init_policy
from reproduction.verify_source import ROOT, identity


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "outputs/causal-20261211")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    output = args.out or root / "runtime/dataset-preparation-audit.json"
    if not Path("/.dockerenv").is_file() or torch.cuda.device_count() != 0:
        raise RuntimeError("This audit requires a local CPU-only Docker invocation")
    checks = []

    def check(name, value):
        checks.append({"name": name, "passed": bool(value)})

    prep_dir = root / "preparation"
    prep = json.loads((prep_dir / "preparation.json").read_text())
    checkpoint_path = prep_dir / "training/last.pt"
    checkpoint_sha = file_hash(checkpoint_path)
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_args_path = prep_dir / "training/args.json"
    saved_args = json.loads(saved_args_path.read_text())
    source = identity()
    command = prep["training_command"]
    from ndm_gym.train_quadrotor import parse_args

    parsed = vars(parse_args(command[command.index("ndm_gym.train_quadrotor") + 1 :]))
    fixed = {"iterations": 1500, "warmup_steps": 32, "num_envs": 2048, "seed": 0, "algo": "supertrack"}
    check("preparation_complete_and_both_subprocesses_succeeded", prep["status"] == "complete"
          and prep["training_return_code"] == prep["evaluation_return_code"] == 0)
    check("preparation_protected_source_matches_pinned_upstream_before_and_after",
          prep["source"]["source_sha256"] == prep["source_after"]["source_sha256"] == source["source_sha256"])
    check("preparation_runner_hash_matches_audited_source", prep["runner_sha256"] == file_hash(ROOT / "reproduction/causal/prepare.py"))
    check("preparation_checkpoint_sha_matches_manifest", checkpoint_sha == prep["checkpoint_sha256"])
    check("preparation_args_file_sha_matches_manifest", file_hash(saved_args_path) == prep["official_args_json_sha256"])
    check("preparation_all_arguments_match_original_parser", parsed == saved_args == ck["args"]
          == prep["expected_official_args"] == prep["actual_checkpoint_args"])
    check("preparation_original_fast_recipe_has_1500_iterations_and_32_warmup_steps",
          all(parsed[name] == value for name, value in fixed.items()))
    check("preparation_checkpoint_finished_1500_iterations_and_3072000_postwarmup_transitions",
          ck["iteration"] == prep["actual_checkpoint_iteration"] == 1500
          and ck["sim_steps"] == prep["checkpoint_sim_steps_excluding_warmup"] == 1500 * 2048)
    check("preparation_includes_65536_warmup_and_3137536_total_physical_transitions",
          prep["physical_training_warmup_transitions"] == 32 * 2048
          and prep["physical_training_transitions_including_warmup"] == (1500 + 32) * 2048)
    with (prep_dir / "training/train_log.csv").open() as stream:
        train_log = list(csv.DictReader(stream))
    check("preparation_training_log_ends_at_expected_budget", int(train_log[-1]["iteration"]) == 1500
          and int(float(train_log[-1]["sim_steps"])) == 1500 * 2048)
    flight_path = ROOT / "reproduction/data/drone_racing/flight-01a-ellipse.npz"
    check("preparation_flight_input_sha_matches_local_input", file_hash(flight_path) == prep["input"]["sha256"])
    metrics_path = prep_dir / "evaluation/metrics.json"
    metrics_text = metrics_path.read_text()
    metrics = json.loads(metrics_text)
    check("evaluation_metrics_sha_matches_manifest", file_hash(metrics_path) == prep["evaluation_metrics_sha256"])
    check("evaluation_stdout_matches_saved_metrics", (prep_dir / "evaluation.stdout.log").read_text().strip() == metrics_text.strip())
    eval_command = prep["evaluation_command"]
    check("evaluation_is_original_256_world_seed0_evaluator", "ndm_gym.evaluate_quadrotor" in eval_command
          and eval_command[eval_command.index("--num_envs") + 1] == "256"
          and eval_command[eval_command.index("--seed") + 1] == "0")
    flight = metrics["flights"]["flight-01a-ellipse"]
    policy = metrics["policy"]
    check("evaluation_is_1500_iteration_checkpoint_with_256_successes", metrics["iteration"] == 1500
          and metrics["num_envs"] == 256 and policy["success_rate"] == 1.0
          and flight["policy"] == policy)
    check("evaluation_uses_unscaled_original_physics", all(value == 1.0 for value in metrics["model"].values()))
    with np.load(prep_dir / "evaluation/rollout_flight-01a-ellipse.npz") as nominal:
        nominal_pos_mm = float(np.linalg.norm(nominal["state"][:, :3] - nominal["reference_p"], axis=-1).mean() * 1000)
        check("saved_nominal_real_physics_rollout_matches_reported_position_error",
              np.isclose(nominal_pos_mm, flight["nominal"]["pos_mm"], rtol=1e-6, atol=1e-6)
              and nominal["state"].shape == (flight["frames"], 13))
    behavior_pi_hash = state_hash(ck["pi"])
    behavior_net_hash = state_hash({k: v for k, v in ck["pi"].items() if k.startswith("net.")})
    datasets = []
    for seed in (0, 1, 2):
        dataset_path = root / f"fixed/data/seed{seed}.pt"
        sidecar_path = dataset_path.with_suffix(".json")
        data = torch.load(dataset_path, map_location="cpu", weights_only=False)
        meta = data["meta"]
        sidecar = json.loads(sidecar_path.read_text())
        tensors = data["tensors"]
        expected_shapes = {"s": (1024, 1280, 13), "s1": (1024, 1280, 13), "u": (1024, 1280, 4),
                           "a_prev": (1024, 1280, 4), "f": (1024, 1280), "done": (1024, 1280)}
        check(f"seed{seed}_tensor_shapes_are_1024_time_1280_worlds", set(tensors) == set(expected_shapes)
              and all(tuple(tensors[key].shape) == shape for key, shape in expected_shapes.items()))
        check(f"seed{seed}_all_tensors_are_cpu_and_finite", all(value.device.type == "cpu"
              and (not value.is_floating_point() or bool(torch.isfinite(value).all())) for value in tensors.values()))
        check(f"seed{seed}_embedded_meta_matches_sidecar", meta == sidecar)
        check(f"seed{seed}_schema_and_seed_and_splits_match_protocol", meta["schema"] == SCHEMA
              and meta["seed"] == seed and meta["steps"] == meta["train_envs"] == 1024 and meta["test_envs"] == 256)
        check(f"seed{seed}_behavior_sha_is_actual_prepared_teacher", meta["behavior_checkpoint_sha256"] == checkpoint_sha
              and meta["behavior_checkpoint"].endswith("/preparation/training/last.pt"))
        check(f"seed{seed}_behavior_budget_matches_actual_checkpoint", meta["behavior_training_sim_steps_excluding_warmup"] == ck["sim_steps"]
              and meta["behavior_training_warmup_steps"] == prep["physical_training_warmup_transitions"])
        hashes = {key: state_hash({key: value}) for key, value in tensors.items()}
        check(f"seed{seed}_all_six_transition_hashes_match_meta", hashes == meta["transition_hashes"])
        init_pi_hash = state_hash(data["initial_pi"])
        initial_net_hash = state_hash({k: v for k, v in data["initial_pi"].items() if k.startswith("net.")})
        regenerated = init_policy(seed, Controls(goal_frames=meta["goal_frames"], goal_stride=meta["goal_stride"]), "cpu")
        check(f"seed{seed}_initial_actor_matches_100000_plus_seed_initialization", init_pi_hash == state_hash(regenerated.state_dict()))
        check(f"seed{seed}_initial_actor_is_not_prepared_teacher", init_pi_hash != behavior_pi_hash and initial_net_hash != behavior_net_hash)
        prefixes = []
        heldout = DatasetReplay(data, split="test")
        for budget, rows in ((131072, 128), (524288, 512), (1048576, 1024)):
            replay = DatasetReplay(data, samples=budget)
            check(f"seed{seed}_budget{budget}_is_exact_whole_training_prefix", replay.steps == rows and replay.worlds == 1024
                  and all(torch.equal(replay.tensors[key], value[:rows, :1024]) for key, value in tensors.items())
                  and heldout.steps == 1024 and heldout.worlds == 256
                  and all(torch.equal(heldout.tensors[key], value[:, 1024:]) for key, value in tensors.items()))
            prefixes.append({"training_transitions": budget, "whole_time_rows": rows, "training_worlds": 1024})
        check(f"seed{seed}_transition_counts_match_tensor_splits", meta["independent_training_transitions"] == 1048576
              and meta["independent_holdout_transitions"] == 262144)
        command_path = root / f"commands/collect-s{seed}.json"
        record = json.loads(command_path.read_text())
        argv = record["argv"]
        check(f"seed{seed}_collect_command_completed_with_correct_seed_and_teacher", record["status"] == "complete"
              and record["returncode"] == 0 and argv[argv.index("--seed") + 1] == str(seed)
              and argv[argv.index("--behavior-ckpt") + 1].endswith("/preparation/training/last.pt"))
        log_meta = json.loads((root / f"commands/collect-s{seed}.stdout.log").read_text().strip())
        check(f"seed{seed}_collect_stdout_matches_dataset_meta", log_meta == meta)
        datasets.append({"seed": seed, "path": str(dataset_path.relative_to(ROOT)), "bytes": dataset_path.stat().st_size,
                         "file_sha256": file_hash(dataset_path), "sidecar_sha256": file_hash(sidecar_path),
                         "tensor_shapes": {key: list(value.shape) for key, value in tensors.items()},
                         "tensor_dtypes": {key: str(value.dtype) for key, value in tensors.items()},
                         "transition_hashes": hashes, "initial_pi_sha256": init_pi_hash, "initial_network_sha256": initial_net_hash,
                         "behavior_checkpoint_sha256": meta["behavior_checkpoint_sha256"], "prefixes": prefixes,
                         "training_transitions": 1048576, "holdout_transitions": 262144,
                         "collection_wall_s": meta["collection_wall_s"], "collect_subprocess_wall_s": record["subprocess_wall_s"]})
        del data, tensors, replay, heldout, regenerated
    check("three_dataset_files_are_distinct", len({row["file_sha256"] for row in datasets}) == 3)
    check("three_initial_actors_and_their_network_weights_are_distinct", len({row["initial_pi_sha256"] for row in datasets}) == 3
          and len({row["initial_network_sha256"] for row in datasets}) == 3)
    check("three_streams_are_distinct_for_every_transition_field", all(len({row["transition_hashes"][key]
          for row in datasets}) == 3 for key in ("s", "s1", "u", "a_prev", "f", "done")))
    suites, tasks = [], []
    for path in sorted(root.glob("suite-collect-shard*.json")):
        suite = json.loads(path.read_text())
        check(f"{path.name}_collect_code_hashes_match_local_audited_source", all(
            file_hash(ROOT / "reproduction/causal" / name) == digest for name, digest in suite["code_sha256"].items()))
        check(f"{path.name}_uses_prepared_teacher", suite["args"]["behavior_ckpt"].endswith("/preparation/training/last.pt"))
        tasks.extend(suite["tasks"])
        suites.append({"path": str(path.relative_to(ROOT)), "sha256": file_hash(path), "tasks": suite["tasks"]})
    check("collect_suite_shards_cover_each_seed_once", sorted(tasks) == [0, 1, 2])
    result = {"schema": "quadrotor-preparation-dataset-audit-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "passed": all(row["passed"] for row in checks), "checks_count": len(checks),
              "failed_checks": [row["name"] for row in checks if not row["passed"]], "checks": checks,
              "audit_runtime": {"docker": True, "device": "cpu", "visible_cuda_devices": 0, "python": platform.python_version(),
                                "torch": torch.__version__},
              "preparation": {"path": str(prep_dir.relative_to(ROOT)), "status": prep["status"],
                              "checkpoint_sha256": checkpoint_sha, "behavior_pi_sha256": behavior_pi_hash,
                              "behavior_network_sha256": behavior_net_hash, "protected_source_files": len(source["source_sha256"]),
                              "base_commit": source["base_commit"], "iterations": ck["iteration"], "training_worlds": 2048,
                              "warmup_steps": 32, "post_warmup_transitions": ck["sim_steps"], "warmup_transitions": 65536,
                              "total_training_transitions": 3137536, "external_training_wall_s": prep["external_training_wall_s"],
                              "official_checkpoint_wall_s": ck["wall_time"], "external_evaluation_wall_s": prep["external_evaluation_wall_s"],
                              "retained_checkpoint_files": len(list((prep_dir / "training").glob("*.pt")))},
              "evaluation": {"metrics_sha256": file_hash(metrics_path), "num_envs": metrics["num_envs"],
                             "recorded_successes": int(policy["success_rate"] * metrics["num_envs"]), "policy": policy,
                             "frames": flight["frames"], "seconds": flight["seconds"], "nominal_pos_mm_recomputed": nominal_pos_mm,
                             "evidence_scope": "Audits the pinned original real-physics evaluator's command, source, completed stdout, hashed metrics, and saved nominal trajectory. The 256 perturbed trajectories are not saved by that evaluator; this CPU audit does not rerun simulation."},
              "datasets": datasets, "dataset_file_bytes_total": sum(row["bytes"] for row in datasets),
              "independent_training_transitions_total": 3 * 1048576, "independent_holdout_transitions_total": 3 * 262144,
              "collect_suites": suites}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "checks": len(checks), "failed_checks": result["failed_checks"], "out": str(output)}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
