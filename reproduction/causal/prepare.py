"""Measure same-device preparation with the unchanged ST fast seed-0 recipe.

python -m reproduction.causal.prepare --out outputs/causal-20261211/preparation \
    --data-dir reproduction/data/drone_racing --seed 0 --evaluate

The preparation actor is a behavior policy for later fixed-data collection. It
is separate from the freshly initialized actors in the controlled experiments.
This command launches exactly one official trainer and optionally its official
256-world evaluator. It never changes source, packages, drivers, or the recipe.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from reproduction.train import digest, packages, run_logged, write_json
from reproduction.verify_source import ROOT, identity

CONFIG = "quadrotor-supertrack-fast"
FLIGHT = "flight-01a-ellipse"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--out", type=Path, default=ROOT / "outputs/causal-20261211/preparation")
    result.add_argument("--data-dir", type=Path, default=ROOT / "reproduction/data/drone_racing")
    result.add_argument("--seed", type=int, choices=(0,), default=0, help="this shared preparation uses fixed seed 0")
    result.add_argument("--seed0", action="store_const", const=0, dest="seed", help=argparse.SUPPRESS)
    result.add_argument("--evaluate", action="store_true", help="run the unchanged official evaluator with 256 worlds, seed 0")
    result.add_argument("--dry-run", action="store_true", help="verify source and print commands; do not train or write output")
    return result


def gpu_identity():
    """Read NVML identity without creating an extra torch CUDA context."""
    command = ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,driver_version,memory.total",
               "--format=csv,noheader"]
    try:
        result = {"command": command, "query_output": subprocess.check_output(command, text=True, stderr=subprocess.STDOUT),
                  "query_succeeded": True}
    except (OSError, subprocess.CalledProcessError) as error:
        result = {"command": command, "query_succeeded": False, "query_error": str(error)}
    return {**result, "visibility_environment": {key: os.environ.get(key) for key in (
        "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "NVIDIA_VISIBLE_DEVICES", "NDM_GPU_UUID")}}


def active_device():
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Preparation requires exactly one assigned visible CUDA device")
    prop = torch.cuda.get_device_properties(0)
    uuid = getattr(prop, "uuid", None)
    if uuid is None:
        raise RuntimeError("Torch did not expose the assigned device UUID")
    return {"gpu_name": prop.name, "gpu_uuid": str(uuid), "cuda_visible_index": 0,
            "capability": list(torch.cuda.get_device_capability(0)), "memory_bytes": prop.total_memory}


def main(argv=None):
    args = parser().parse_args(argv)
    if not Path("/.dockerenv").is_file():
        raise RuntimeError("Run prepare through the repository Docker runner")
    started = time.perf_counter()
    source = identity()
    output, data = args.out.resolve(), args.data_dir.resolve()
    training, evaluation = output / "training", output / "evaluation"
    options = ["--config", CONFIG, "--flight", FLIGHT, "--seed", "0",
               "--data_dir", str(data), "--log_dir", str(training)]
    from ndm_gym.train_quadrotor import parse_args

    expected = vars(parse_args(options))
    fixed = {"iterations": 1500, "warmup_steps": 32, "num_envs": 2048, "seed": 0, "algo": "supertrack"}
    if any(expected[key] != value for key, value in fixed.items()):
        raise ValueError("Pinned official fast recipe no longer matches the fixed preparation budget")
    train_command = [sys.executable, "-u", "-m", "ndm_gym.train_quadrotor", *options]
    eval_command = [sys.executable, "-u", "-m", "ndm_gym.evaluate_quadrotor", "--ckpt", str(training / "last.pt"),
                    "--data_dir", str(data), "--out", str(evaluation), "--num_envs", "256", "--seed", "0"]
    if args.dry_run:
        print(json.dumps({"no_experiment_run": True, "source": source, "expected_official_args": expected,
                          "training_command": shlex.join(train_command), "evaluation_command": shlex.join(eval_command),
                          "physical_training_transitions_including_warmup": (1500 + 32) * 2048}, indent=2))
        return
    flight = data / (FLIGHT + ".npz")
    if not flight.is_file():
        raise FileNotFoundError(f"Missing flight input: {flight}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite preparation output: {output}")
    output.mkdir(parents=True)
    manifest = {
        "schema": "quadrotor-causal-preparation-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "prepared", "config": CONFIG, "flight": FLIGHT, "seed": 0,
        "official_config_unmodified": True, "purpose": "shared behavior policy and initial WM, trained on this server",
        "source": source, "runner_sha256": digest(Path(__file__)), "python": sys.version,
        "packages": packages(), "gpu": gpu_identity(), "platform": platform.platform(),
        "docker_image_environment": os.environ.get("NDM_IMAGE"),
        "input": {"path": str(flight), "sha256": digest(flight)},
        "expected_official_args": expected, "training_command": train_command,
        "evaluation_command": eval_command if args.evaluate else None,
        "cache_environment": {key: os.environ.get(key) for key in (
            "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH")},
        "clock_definitions": {
            "external_training_wall_s": "Full trainer subprocess: Python imports, simulator setup, normalizers, warmup, compilation, graph capture, all updates, stdout logging, all checkpoint serialization and process exit. Excludes container/image setup, this recorder's checks and evaluation.",
            "official_checkpoint_wall_s": "Upstream checkpoint wall_time: begins after the 32 warmup collections and ends before final checkpoint serialization; includes compilation and graph capture after that boundary.",
            "external_evaluation_wall_s": "Separate full official evaluator subprocess; excluded from training preparation cost.",
        },
    }
    path = output / "preparation.json"
    write_json(path, manifest)
    try:
        manifest["status"] = "training"
        write_json(path, manifest)
        code, elapsed = run_logged(train_command, output / "training.stdout.log")
        manifest.update(training_return_code=code, external_training_wall_s=elapsed)
        if code:
            raise RuntimeError(f"Official preparation trainer exited with code {code}")
        import torch

        checkpoint_path = training / "last.pt"
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        saved_args = json.loads((training / "args.json").read_text())
        if ck["args"] != expected or saved_args != expected:
            raise ValueError("Preparation checkpoint/args.json do not match the unmodified official parser")
        if ck["iteration"] != 1500 or ck["sim_steps"] != 1500 * 2048:
            raise ValueError("Preparation did not finish the fixed 1500-iteration budget")
        manifest.update(
            actual_checkpoint_iteration=ck["iteration"], actual_checkpoint_args=ck["args"],
            official_checkpoint_wall_s=ck["wall_time"], checkpoint_sim_steps_excluding_warmup=ck["sim_steps"],
            physical_training_warmup_transitions=32 * 2048,
            physical_training_transitions_including_warmup=(1500 + 32) * 2048,
            checkpoint_path=str(checkpoint_path), checkpoint_sha256=digest(checkpoint_path),
            official_args_json_sha256=digest(training / "args.json"), all_saved_arguments_match_parser=True,
            torch_cuda_build=torch.version.cuda, torch_compiled_cuda_architectures=torch.cuda.get_arch_list(),
            device=active_device(),
        )
        del ck
        if args.evaluate:
            manifest["status"] = "evaluating"
            write_json(path, manifest)
            code, elapsed = run_logged(eval_command, output / "evaluation.stdout.log")
            manifest.update(evaluation_return_code=code, external_evaluation_wall_s=elapsed)
            if code:
                raise RuntimeError(f"Official preparation evaluator exited with code {code}")
            metrics = evaluation / "metrics.json"
            manifest.update(evaluation_metrics_path=str(metrics), evaluation_metrics_sha256=digest(metrics))
        source_after = identity()
        if source_after["source_sha256"] != source["source_sha256"]:
            raise ValueError("Protected official source changed during preparation")
        if digest(flight) != manifest["input"]["sha256"]:
            raise ValueError("Flight input changed during preparation")
        manifest.update(source_after=source_after, status="complete", evaluation_completed=bool(args.evaluate),
                        recorder_total_wall_s=time.perf_counter() - started,
                        completed_utc=datetime.now(timezone.utc).isoformat())
        write_json(path, manifest)
        print(json.dumps(manifest, indent=2), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}",
                        recorder_total_wall_s=time.perf_counter() - started)
        write_json(path, manifest)
        raise


if __name__ == "__main__":
    main()
