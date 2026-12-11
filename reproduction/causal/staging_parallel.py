"""Extra GPU-4 smoke jobs that warm the frozen causal protocol's compile cache.

These eight-update jobs are explicitly excluded from formal results and timing.
Run critic and increment roles in separate bounded containers on GPU 4 only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def invoke(command, tag, root):
    records = root / "commands"
    records.mkdir(parents=True, exist_ok=True)
    path, log = records / f"{tag}.json", records / f"{tag}.stdout.log"
    if path.exists() or log.exists():
        raise FileExistsError(f"Refusing to overwrite smoke attempt: {tag}")
    value = {"formal": False, "purpose": "parallel compilation smoke; excluded from scientific and performance results",
             "argv": command, "status": "running", "started_unix": time.time(),
             "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(path, value)
    began = time.perf_counter()
    print(f"START {tag}", flush=True)
    with log.open("x") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    value.update(status="complete" if result.returncode == 0 else "failed", returncode=result.returncode,
                 subprocess_wall_s=time.perf_counter() - began)
    write(path, value)
    print(f"{value['status'].upper()} {tag} wall_s={value['subprocess_wall_s']:.2f}", flush=True)
    result.check_returncode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("critic", "increment", "compare"))
    p.add_argument("--root", type=Path, default=Path("outputs/causal-20261211/smoke/fixed/parallel-01"))
    p.add_argument("--accel-checkpoint", type=Path,
                   default=Path("outputs/causal-20261211/smoke/fixed/attempt-01/fixed/wm/accel/last.pt"))
    p.add_argument("--dataset", type=Path, default=Path("outputs/causal-20261211/smoke/backend/attempt-01/data.pt"))
    args = p.parse_args()
    if "smoke" not in args.root.parts:
        raise ValueError("Parallel staging outputs must stay under an explicit smoke path")
    if args.role == "compare":
        import numpy as np
        import torch

        original = args.accel_checkpoint.parents[2] / "actor/increment/off"
        repeated = args.root / "actor/increment/off"
        a = torch.load(original / "last.pt", map_location="cpu", weights_only=False)["pi"]
        b = torch.load(repeated / "last.pt", map_location="cpu", weights_only=False)["pi"]
        difference = {}
        for key in a:
            if not torch.equal(a[key], b[key]):
                delta = (a[key].double() - b[key].double())
                difference[key] = {"max_absolute": float(delta.abs().max()), "l2": float(delta.norm()),
                                   "reference_l2": float(a[key].double().norm()), "different_values": int((delta != 0).sum()),
                                   "total_values": a[key].numel()}
        with np.load(original / "evaluation.npz", allow_pickle=False) as left, np.load(repeated / "evaluation.npz", allow_pickle=False) as right:
            da, db = left["position_distance_m"].astype(np.float64), right["position_distance_m"].astype(np.float64)
            delta = np.abs(da - db)
            alive = np.arange(da.shape[0])[:, None] <= left["until_step"][None]
            distances = {"max_absolute_m": float(delta.max()), "mean_absolute_m": float(delta.mean()),
                         "max_until_first_failure_m": float(delta[alive].max()), "mean_until_first_failure_m": float(delta[alive].mean()),
                         "relative_l2": float(np.linalg.norm(da - db) / np.linalg.norm(da))}
        report = {"formal": False, "purpose": "CPU-only numerical audit of repeated smoke; no training or evaluation",
                  "original": str(original), "parallel": str(repeated), "pi_differing_tensors": difference,
                  "distance_difference": distances}
        target = args.root / "comparison-increment-off-numerics.json"
        if target.exists():
            raise FileExistsError(target)
        write(target, report)
        print(json.dumps(report, indent=2), flush=True)
        return
    entry = [sys.executable, "-u", "-m", "reproduction.causal.training"]
    shared = ["--compile", "--compile-mode", "default", "--log-every", "1"]

    def actor(kind, arm, checkpoint):
        invoke([*entry, "actor", "--wm-ckpt", str(checkpoint), "--critic", arm,
                "--out", str(args.root / "actor" / kind / arm), "--actor-updates", "8", "--eval-envs", "4", *shared],
               f"actor-{kind}-{arm}", args.root)

    if args.role == "critic":
        actor("accel", "on", args.accel_checkpoint)
    else:
        out = args.root / "wm/increment"
        invoke([*entry, "wm", "--dataset", str(args.dataset), "--samples", "2048", "--kind", "increment",
                "--out", str(out), "--wm-updates", "8", "--actor-updates", "8", "--wm-batch", "512",
                "--actor-batch", "256", "--horizon", "32", *shared], "wm-increment", args.root)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(actor, "increment", arm, out / "last.pt") for arm in ("off", "on")]
            errors = []
            for future in futures:
                try:
                    future.result()
                except Exception as error:
                    errors.append(repr(error))
            if errors:
                raise RuntimeError("Parallel smoke failed: " + "; ".join(errors))


if __name__ == "__main__":
    main()
