"""Retained, sequential GPU staging for backend and fixed-data experiment paths.

The output root must be new. These short runs never enter the formal study's
directory patterns or performance means. Every command retains argv, exit code,
wall time and stdout; a failure leaves its evidence intact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .backend import file_sha256, write_json
from .backend_suite import invoke


def recorded(command, tag, root, complete):
    records = root / "commands"
    records.mkdir(parents=True, exist_ok=True)
    record, log = records / f"{tag}.json", records / f"{tag}.stdout.log"
    if record.exists() or log.exists() or complete.exists():
        raise FileExistsError(f"staging evidence already exists: {tag}")
    value = {"argv": command, "status": "running", "started_unix": time.time()}
    write_json(record, value)
    began = time.perf_counter()
    with log.open("x") as f:
        result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
    value.update(returncode=result.returncode, subprocess_wall_s=time.perf_counter() - began,
                 status="complete" if result.returncode == 0 and complete.exists() else "failed")
    if complete.is_file():
        value["completion_sha256"] = file_sha256(complete)
    write_json(record, value)
    print(f"{value['status']} {tag} seconds={value['subprocess_wall_s']:.2f}", flush=True)
    if value["status"] != "complete":
        raise RuntimeError(f"staging failed: {log}")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--behavior-ckpt", type=Path, default=Path("outputs/causal-20261211/behavior/supertrack-fast-seed0.pt"))
    p.add_argument("--dataset", type=Path, help="reuse a previously retained tiny staging dataset")
    p.add_argument("--stage", choices=("all", "backend", "fixed"), default="all")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"no_experiment_run": True, "stage": args.stage, "root": str(args.root)}, indent=2))
        return
    root = args.root.resolve()
    if root.exists():
        raise FileExistsError(f"staging output must be new: {root}")
    root.mkdir(parents=True)
    dataset = args.dataset.resolve() if args.dataset else root / "data.pt"
    training = [sys.executable, "-u", "-m", "reproduction.causal.training"]
    records = []
    if args.dataset is None:
        records.append(recorded([*training, "collect", "--behavior-ckpt", str(args.behavior_ckpt), "--out", str(dataset),
                    "--seed", "0", "--train-envs", "32", "--test-envs", "8", "--steps", "64",
                    "--data-dir", "reproduction/data/drone_racing"], "tiny-collection", root, dataset))
    if args.stage in ("all", "backend"):
        from .analysis_backend import verify_run, verify_pair
        pairs = []
        for mode in ("fixed", "online"):
            runs = {}
            for arm in ("physics", "learned"):
                output = root / "backend" / mode / "seed0" / arm
                command = [sys.executable, "-u", "-m", "reproduction.causal.backend", "--mode", mode, "--backend", arm,
                    "--ckpt", str(args.behavior_ckpt), "--dataset", str(dataset), "--out", str(output), "--seed", "0",
                    "--iterations", "10", "--num-envs", "32", "--horizon", "4", "--pi-batch", "16", "--wm-batch", "16",
                    "--wm-batches", "1", "--buffer-steps", "64", "--eval-every", "0", "--eval-envs", "4", "--log-every", "1", "--skip-forward"]
                invoke(command, f"{mode}-s0-{arm}", root / "backend/commands", output)
                runs[arm] = verify_run(output)
            pairs.append(verify_pair(runs["physics"], runs["learned"]))
        write_json(root / "backend-pair-audit.json", {"success": True, "pairs": pairs})
        print("Backend fixed/online pair audits passed", flush=True)
    if args.stage in ("all", "fixed"):
        for kind in ("accel", "increment"):
            wm = root / "fixed/wm" / kind
            records.append(recorded([*training, "wm", "--dataset", str(dataset), "--samples", "2048", "--kind", kind,
                    "--out", str(wm), "--wm-updates", "8", "--actor-updates", "8", "--wm-batch", "512", "--actor-batch", "256",
                    "--horizon", "32", "--compile", "--compile-mode", "default", "--eval-batch", "32", "--log-every", "1"],
                    f"wm-{kind}", root, wm / "last.pt"))
            for critic in ("off", "on"):
                actor = root / "fixed/actor" / kind / critic
                records.append(recorded([*training, "actor", "--wm-ckpt", str(wm / "last.pt"), "--critic", critic,
                        "--out", str(actor), "--eval-envs", "4", "--compile", "--compile-mode", "default", "--log-every", "1"],
                        f"actor-{kind}-{critic}", root, actor / "last.pt"))
                from .analyze import flight_evidence
                metrics = json.loads((actor / "metrics.json").read_text())
                flight_evidence(actor, metrics["policy"])
        print("Both WM parameterizations and critic arms passed compiled GPU staging", flush=True)
    write_json(root / "staging.json", {"success": True, "stage": args.stage, "records": records,
                "dataset": str(dataset), "dataset_sha256": file_sha256(dataset), "formal_results": False})


if __name__ == "__main__":
    main()
