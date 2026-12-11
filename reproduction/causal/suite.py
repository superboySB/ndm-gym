"""Run the fixed-data study as a resumable, explicitly bounded matrix.

Run one shard per assigned GPU. Accuracy jobs can share the GPU via --workers;
their wall clocks must not be used as isolated performance measurements.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from .protocol import SAMPLE_BUDGETS, SEEDS, file_hash, write_json


def invoke(command, tag, root, complete):
    records = root / "commands"
    records.mkdir(parents=True, exist_ok=True)
    if complete.exists():
        print(f"SKIP completed {tag}", flush=True)
        return
    record = records / f"{tag}.json"
    if record.exists():
        raise FileExistsError(f"Earlier attempt exists for {tag}; inspect its log before retrying")
    value = {"argv": command, "status": "running", "started_unix": time.time()}
    write_json(value, record)
    started = time.perf_counter()
    with (records / f"{tag}.stdout.log").open("x") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    value.update(status="complete" if result.returncode == 0 else "failed",
                 returncode=result.returncode, subprocess_wall_s=time.perf_counter() - started)
    write_json(value, record)
    print(f"{value['status'].upper()} {tag} wall_s={value['subprocess_wall_s']:.2f}", flush=True)
    result.check_returncode()
    if not complete.exists():
        raise RuntimeError(f"Expected completion artifact missing: {complete}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "fixed"))
    parser.add_argument("--root", type=Path, default=Path("outputs/causal-20261211"))
    parser.add_argument("--behavior-ckpt", type=Path)
    parser.add_argument("--data-dir", default="reproduction/data/drone_racing")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--samples", type=int, nargs="+", default=list(SAMPLE_BUDGETS))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wm-updates", type=int, default=1000)
    parser.add_argument("--actor-updates", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.workers < 1:
        parser.error("Expected valid shard and positive worker count")
    if args.stage == "collect" and args.behavior_ckpt is None:
        parser.error("collect requires --behavior-ckpt")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    entry = [sys.executable, "-u", "-m", "reproduction.causal.training"]
    compilation = ["--compile", "--compile-mode", args.compile_mode] if args.compile else []
    tasks = list(args.seeds) if args.stage == "collect" else [(s, n) for s in args.seeds for n in args.samples]
    tasks = [task for i, task in enumerate(tasks) if i % args.shards == args.shard]
    metadata = {"args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                "tasks": tasks, "accuracy_wall_times_are_concurrent": args.workers > 1,
                "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                                for name in ("suite.py", "training.py", "protocol.py")}}
    path = root / f"suite-{args.stage}-shard{args.shard}.json"
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError(f"Existing suite controls differ: {path}")
    write_json(metadata, path)

    def run(task):
        if args.stage == "collect":
            seed = task
            dataset = root / "fixed/data" / f"seed{seed}.pt"
            invoke([*entry, "collect", "--behavior-ckpt", str(args.behavior_ckpt), "--out", str(dataset),
                    "--seed", str(seed), "--data-dir", args.data_dir], f"collect-s{seed}", root, dataset)
            return
        seed, samples = task
        dataset = root / "fixed/data" / f"seed{seed}.pt"
        for kind in ("accel", "increment"):
            wm = root / "fixed/wm" / f"s{seed}" / f"n{samples}" / kind
            invoke([*entry, "wm", "--dataset", str(dataset), "--samples", str(samples), "--kind", kind,
                    "--out", str(wm), "--wm-updates", str(args.wm_updates), "--actor-updates", str(args.actor_updates),
                    "--horizon", str(args.horizon), *compilation], f"wm-s{seed}-n{samples}-{kind}", root, wm / "last.pt")
            # Alternate arm order independently of the outcome.
            arms = ("off", "on") if (seed + args.samples.index(samples)) % 2 == 0 else ("on", "off")
            for critic in arms:
                actor = root / "fixed/actor" / f"s{seed}" / f"n{samples}" / kind / critic
                invoke([*entry, "actor", "--wm-ckpt", str(wm / "last.pt"), "--critic", critic,
                        "--out", str(actor), "--eval-envs", str(args.eval_envs), *compilation],
                       f"actor-s{seed}-n{samples}-{kind}-{critic}", root, actor / "last.pt")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, task) for task in tasks]
        errors = []
        for future in futures:
            try:
                future.result()
            except Exception as error:
                errors.append(repr(error))
                print(f"FAILED task: {error}", flush=True)
    if errors:
        raise RuntimeError("Matrix had failed tasks: " + "; ".join(errors))


if __name__ == "__main__":
    main()
