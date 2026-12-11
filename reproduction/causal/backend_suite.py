"""Run backend timing pairs sequentially, with one shard on each assigned GPU.

  python -m reproduction.causal.backend_suite --shard 0 --shards 2
  python -m reproduction.causal.backend_suite --shard 1 --shards 2

There is deliberately no worker pool. A pair never spans GPUs, and its two
backends run consecutively. The six (seed, mode) pairs alternate their arm order.
Partial and failed outputs are retained and never silently overwritten.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .backend import clean_json, file_sha256, write_json

MODES = ("fixed", "online")
SEEDS = (0, 1, 2)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/causal-20261211"))
    p.add_argument("--ckpt", type=Path, help="default: <root>/preparation/training/last.pt")
    p.add_argument("--preparation", type=Path, help="same-device preparation record; discovered prepare.json/preparation.json otherwise")
    p.add_argument("--data-dir", default="reproduction/data/drone_racing")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=2)
    p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--dataset-samples", type=int, default=1_048_576)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--pi-batch", type=int, default=1024)
    p.add_argument("--wm-batch", type=int, default=1024)
    p.add_argument("--wm-batches", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-envs", type=int, default=256)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--initial-policy", choices=("random", "checkpoint"), default="random")
    p.add_argument("--learned-implementation", choices=("plain", "fused"), default="fused")
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--skip-forward", action="store_true")
    p.add_argument("--skip-cache-warmup", action="store_true", help="debugging only; formal runs warm both backend implementations")
    p.add_argument("--dry-run", action="store_true")
    return p


def paired_tasks(seeds, modes, shard: int, shards: int):
    if not 0 <= shard < shards:
        raise ValueError("expected 0 <= shard < shards")
    if len(set(seeds)) != len(seeds) or len(set(modes)) != len(modes):
        raise ValueError("seeds and modes must not be duplicated")
    tasks = [(seed, mode) for seed in seeds for mode in modes]
    result = []
    for index, (seed, mode) in enumerate(tasks):
        if index % shards == shard:
            arms = ("physics", "learned") if (seed + MODES.index(mode)) % 2 == 0 else ("learned", "physics")
            result.append((seed, mode, arms))
    return result


def _find_fields(obj, names, prefix=""):
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            location = f"{prefix}.{key}" if prefix else key
            if key in names:
                found.append((location, value))
            found.extend(_find_fields(value, names, location))
    return found


def preparation_record(root: Path, explicit: Path | None, ckpt: Path):
    """Accept a measured server subprocess clock; reject missing/ambiguous costs."""
    candidates = [explicit] if explicit else [root / "preparation.json", root / "prepare.json",
        root / "preparation/preparation.json", root / "preparation/prepare.json", root / "commands/preparation.json"]
    existing = [path for path in candidates if path and path.is_file()]
    if not existing:
        raise FileNotFoundError("same-device prepare.json/preparation.json is required; historical checkpoint clocks are not preparation costs")
    records = []
    names = ("external_training_wall_s", "external_training_wall_seconds", "external_training_wall_time_s")
    for path in existing:
        value = json.loads(path.read_text())
        fields = _find_fields(value, names)
        if not fields:
            # Our command recorder's clock also covers the actual training subprocess.
            fields = _find_fields(value, ("subprocess_wall_s",))
        numeric = [(key, float(v)) for key, v in fields if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not numeric or len({v for _, v in numeric}) != 1 or not all(0 < v < float("inf") for _, v in numeric):
            raise ValueError(f"missing or ambiguous measured external training wall in {path}")
        status = value.get("status")
        if status is not None and status not in ("complete", "completed", "success"):
            raise ValueError(f"preparation was not completed: {path}")
        if value.get("returncode", value.get("return_code", 0)) != 0:
            raise ValueError(f"preparation failed: {path}")
        hashes = _find_fields(value, ("checkpoint_sha256", "final_checkpoint_sha256", "ckpt_sha256"))
        if hashes and any(v != file_sha256(ckpt) for _, v in hashes):
            raise ValueError(f"preparation checkpoint hash differs: {path}")
        devices = _find_fields(value, ("gpu", "gpu_name", "gpu_uuid", "device_name"))
        records.append({"path": str(path), "sha256": file_sha256(path), "field": numeric[0][0],
                        "external_training_wall_s": numeric[0][1], "device_fields": dict(devices)})
    if len({item["external_training_wall_s"] for item in records}) != 1:
        raise ValueError("prepare.json and preparation.json disagree; provide --preparation explicitly")
    return records[0]


def command(args, seed, mode, arm, root, ckpt, preparation):
    out = root / "backend" / mode / f"seed{seed}" / arm
    argv = [sys.executable, "-u", "-m", "reproduction.causal.backend", "--mode", mode, "--backend", arm,
        "--ckpt", str(ckpt), "--dataset", str(root / "fixed/data" / f"seed{seed}.pt"), "--out", str(out),
        "--data-dir", args.data_dir, "--seed", str(seed), "--iterations", str(args.iterations),
        "--dataset-samples", str(args.dataset_samples), "--num-envs", str(args.num_envs), "--horizon", str(args.horizon),
        "--pi-batch", str(args.pi_batch), "--wm-batch", str(args.wm_batch), "--wm-batches", str(args.wm_batches),
        "--eval-every", str(args.eval_every), "--eval-envs", str(args.eval_envs), "--log-every", str(args.log_every),
        "--initial-policy", args.initial_policy, "--learned-implementation", args.learned_implementation,
        "--wm-preparation-seconds", str(preparation["external_training_wall_s"]),
        "--wm-preparation-source", f"{preparation['path']}:{preparation['field']}"]
    for flag in ("no_graphs", "no_compile", "skip_forward"):
        if getattr(args, flag):
            argv.append("--" + flag.replace("_", "-"))
    return argv, out


def invoke(argv: list[str], tag: str, records: Path, output: Path):
    record, log = records / f"{tag}.json", records / f"{tag}.stdout.log"
    if record.exists():
        previous = json.loads(record.read_text())
        if previous.get("argv") != argv:
            raise ValueError(f"earlier command controls differ: {record}")
        if previous.get("status") == "complete" and (output / "metrics.json").is_file() and (output / "last.pt").is_file():
            print(f"SKIP complete {tag}", flush=True)
            return {"tag": tag, "status": "skipped_complete", "record": str(record)}
        raise FileExistsError(f"earlier incomplete or failed attempt retained at {record}; choose a new root for a reviewed rerun")
    if (output / "metrics.json").is_file() and (output / "last.pt").is_file():
        # The complete backend entry point can also have been launched directly.
        protocol = json.loads((output / "protocol.json").read_text())
        from .backend import parser as backend_parser
        expected = vars(backend_parser().parse_args(argv[4:]))
        if clean_json(expected) != protocol["arguments"]:
            raise ValueError(f"existing completed output controls differ: {output}")
        print(f"SKIP adopted complete {tag}", flush=True)
        return {"tag": tag, "status": "skipped_complete_without_command_record", "output": str(output)}
    if output.exists() or log.exists():
        raise FileExistsError(f"partial outputs retained for {tag}; no files will be overwritten")
    records.mkdir(parents=True, exist_ok=True)
    value = {"argv": argv, "status": "running", "started_unix": time.time(), "pid": os.getpid(), "output": str(output)}
    write_json(record, value)
    began = time.perf_counter()
    try:
        with log.open("x") as stream:
            result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT)
        value.update(returncode=result.returncode, subprocess_wall_s=time.perf_counter() - began)
        complete = result.returncode == 0 and (output / "metrics.json").is_file() and (output / "last.pt").is_file()
        value["status"] = "complete" if complete else "failed"
        if complete:
            value["metrics_sha256"] = file_sha256(output / "metrics.json")
            value["checkpoint_sha256"] = file_sha256(output / "last.pt")
    except BaseException as error:
        value.update(status="failed", subprocess_wall_s=time.perf_counter() - began, exception=repr(error))
        write_json(record, value)
        raise
    write_json(record, value)
    print(f"{value['status'].upper()} {tag} wall_s={value['subprocess_wall_s']:.2f}", flush=True)
    if value["status"] != "complete":
        raise RuntimeError(f"backend process failed ({value['returncode']}): inspect {log}")
    return {"tag": tag, "status": "complete", "record": str(record)}


def main(argv=None):
    args = parser().parse_args(argv)
    tasks = paired_tasks(args.seeds, args.modes, args.shard, args.shards)
    root = args.root.resolve()
    ckpt = (args.ckpt or root / "preparation/training/last.pt").resolve()
    if args.dry_run:
        print(json.dumps({"no_experiment_run": True, "tasks": tasks, "root": str(root), "ckpt": str(ckpt)}, indent=2))
        return
    preparation = preparation_record(root, args.preparation, ckpt)
    records = root / "backend/commands"
    records.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "backend" / f"suite-shard{args.shard}.json"
    manifest = {"schema": "ndm.backend.suite.v1", "arguments": vars(args), "tasks": tasks, "preparation": preparation,
                "execution": "sequential processes; each pair remains on the shard GPU; no within-GPU concurrency",
                "source_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in
                                  ("backend_suite.py", "backend.py", "analysis_backend.py")}}
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != clean_json(manifest):
        raise ValueError(f"existing shard controls differ: {manifest_path}")
    write_json(manifest_path, manifest)
    # The shard lock protects accidental duplicate launches in the same output root.
    with (root / "backend" / f"shard{args.shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outcomes, errors, warmups = [], [], []
        if not args.skip_cache_warmup:
            warmed_modes = set()
            for seed, mode, _ in tasks:
                if mode in warmed_modes:
                    continue
                warmed_modes.add(mode)
                for arm in ("physics", "learned"):
                    warm_args = copy.copy(args)
                    warm_args.iterations, warm_args.eval_every, warm_args.eval_envs = 4, 0, 1
                    warm_args.skip_forward = True
                    warm_argv, _ = command(warm_args, seed, mode, arm, root, ckpt, preparation)
                    warm_output = root / "backend/cache_warmup" / f"shard{args.shard}" / mode / arm
                    warm_argv[warm_argv.index("--out") + 1] = str(warm_output)
                    tag = f"warmup-shard{args.shard}-{mode}-{arm}"
                    # A warmup failure invalidates this shard's timing condition.
                    outcome = invoke(warm_argv, tag, records, warm_output)
                    warm_record_path = records / f"{tag}.json"
                    wall = json.loads(warm_record_path.read_text())["subprocess_wall_s"] if warm_record_path.is_file() else None
                    warmups.append({**outcome, "subprocess_wall_s": wall, "mode": mode, "backend": arm})
        write_json(root / "backend" / f"cache-warmup-shard{args.shard}.json", {
            "condition": "per-GPU per-mode per-backend 4-iteration same-shape warmup; excluded from formal means",
            "warmups": warmups, "total_subprocess_wall_s": sum(item["subprocess_wall_s"] for item in warmups if item["subprocess_wall_s"] is not None),
            "unmeasured_adopted_warmups": sum(item["subprocess_wall_s"] is None for item in warmups),
            "skipped": args.skip_cache_warmup})
        for seed, mode, arms in tasks:
            try:
                for arm in arms:
                    argv, output = command(args, seed, mode, arm, root, ckpt, preparation)
                    outcomes.append(invoke(argv, f"{mode}-s{seed}-{arm}", records, output))
            except Exception as error:
                errors.append({"seed": seed, "mode": mode, "error": repr(error)})
                print(f"FAILED pair seed={seed} mode={mode}: {error}", flush=True)
        write_json(root / "backend" / f"status-shard{args.shard}.json", {"outcomes": outcomes, "errors": errors})
    # Each shard produces a uniquely named partial report, avoiding a write race.
    from .analysis_backend import analyze, save_report
    try:
        summary = analyze(root, allow_partial=True)
        save_report(summary, root / "backend" / f"summary-shard{args.shard}")
    except Exception as error:
        errors.append({"analysis_error": repr(error)})
    if errors:
        raise RuntimeError("backend suite had errors: " + json.dumps(errors))


if __name__ == "__main__":
    main()
