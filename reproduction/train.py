"""Record and run one official quadrotor recipe in this checkout, inside Docker.

There is no local reimplementation of a simulator, policy, model or loss here.
The subprocess is the original ndm_gym.train_quadrotor module. Evaluation is an
explicit --evaluate option; no seed loops or background jobs are started.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from reproduction.verify_source import ROOT, identity

CONFIGS = tuple(f"quadrotor-{algorithm}-{preset}"
                for algorithm in ("supertrack", "supermimic") for preset in ("fast", "accurate"))


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", choices=CONFIGS, required=True)
    result.add_argument("--flight", default="flight-01a-ellipse")
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--data-dir", type=Path, default=ROOT / "reproduction/data/drone_racing")
    result.add_argument("--output", type=Path)
    result.add_argument("--keep-checkpoints", action="store_true")
    result.add_argument("--checkpoint-every", type=int)
    result.add_argument("--evaluate", action="store_true", help="After training, run the unchanged 256-world official evaluator")
    result.add_argument("--dry-run", action="store_true", help="Print resolved official arguments; run no training or evaluation")
    result.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="Explicit official trainer options; changes beyond checkpoint logging are labelled a variant")
    return result


def official_arguments(args: argparse.Namespace, data: Path, training: Path) -> list[str]:
    if args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    if Path(args.flight).name != args.flight or args.flight.endswith(".npz"):
        raise ValueError("--flight must be a flight name without a path or .npz suffix")
    if args.checkpoint_every is not None and args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")
    protected = {"--config", "--flight", "--seed", "--data_dir", "--log_dir", "--resume"}
    if any(item.partition("=")[0] in protected for item in args.extra):
        raise ValueError("Do not override run identity, output, or resume through --extra")
    options = ["--config", args.config, "--flight", args.flight, "--seed", str(args.seed),
               "--data_dir", str(data), "--log_dir", str(training)]
    if args.keep_checkpoints:
        options.append("--ckpt_keep")
    if args.checkpoint_every is not None:
        options.extend(("--ckpt_every", str(args.checkpoint_every)))
    return [*options, *args.extra]


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def run_logged(command: list[str], path: Path) -> tuple[int, float]:
    started = time.perf_counter()
    with path.open("x", buffering=1) as log:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                return process.wait(), time.perf_counter() - started
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise


def packages() -> dict:
    names = ("torch", "numpy", "mujoco", "mujoco-warp", "warp-lang", "triton", "h5py")
    return {name: importlib.metadata.version(name) for name in names}


def main() -> None:
    args = parser().parse_args()
    if not Path("/.dockerenv").is_file():
        raise RuntimeError("Use reproduction/run.sh python reproduction/train.py; Docker is required")
    source = identity()
    data = args.data_dir.resolve()
    output = (args.output or ROOT / "outputs" / args.config / args.flight / f"seed{args.seed}").resolve()
    training, evaluation = output / "training", output / "evaluation"
    options = official_arguments(args, data, training)
    from ndm_gym.train_quadrotor import parse_args

    expected = vars(parse_args(options))
    baseline_options = ["--config", args.config, "--flight", args.flight, "--seed", str(args.seed),
                        "--data_dir", str(data), "--log_dir", str(training)]
    baseline = vars(parse_args(baseline_options))
    for key in ("seed", "flight", "data_dir", "log_dir", "resume"):
        if expected[key] != baseline[key]:
            raise ValueError(f"Run identity cannot be changed through an abbreviated --extra option: {key}")
    differences = {key: {"named_recipe": baseline[key], "actual": expected[key]}
                   for key in expected if expected[key] != baseline[key]}
    logging_only = bool(differences) and set(differences) <= {"ckpt_keep", "ckpt_every", "log_every"}
    mode = "official_logging_variant" if logging_only else (
        "explicit_official_argument_variant" if differences else "official_named_recipe")
    train_command = [sys.executable, "-u", "-m", "ndm_gym.train_quadrotor", *options]
    eval_command = [sys.executable, "-u", "-m", "ndm_gym.evaluate_quadrotor", "--ckpt", str(training / "last.pt"),
                    "--data_dir", str(data), "--out", str(evaluation)]
    if args.dry_run:
        print(json.dumps({"train_command": shlex.join(train_command), "evaluate_command": shlex.join(eval_command),
                          "parsed_official_args": expected, "argument_differences": differences, "mode": mode,
                          "source": source, "no_experiment_run": True}, indent=2))
        return
    dataset = data / f"{args.flight}.npz"
    if not dataset.is_file():
        raise FileNotFoundError(f"Missing {dataset}; use reproduction/run.sh download first")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new --output")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "status": "prepared",
        "config": args.config, "flight": args.flight, "seed": args.seed,
        "mode": mode, "argument_differences": differences, "named_recipe_arguments": baseline,
        "official_config_unmodified": not bool(differences),
        "training_algorithm_budget_unmodified": not differences or logging_only,
        "extra_official_arguments": args.extra, "source": source, "python": sys.version,
        "packages": packages(), "docker_image": os.environ.get("NDM_IMAGE"),
        "dataset": {"path": str(dataset.relative_to(ROOT)) if dataset.is_relative_to(ROOT) else str(dataset),
                    "sha256": digest(dataset)}, "runner_sha256": digest(Path(__file__)),
        "train_command": train_command, "evaluation_command": eval_command if args.evaluate else None,
        "expected_official_args": expected,
        "cache_environment": {key: os.environ.get(key) for key in (
            "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH")},
        "clock_definitions": {
            "external_training_wall_s": "Full trainer subprocess including imports, setup, warmup, compilation, training and writes; excludes image build/startup, source check, dataset download and evaluation.",
            "official_wall_time_s": "Upstream checkpoint wall_time; begins after warmup, includes subsequent compilation/graph capture, ends before last checkpoint write.",
        },
    }
    path = output / "reproduction.json"
    write_json(path, manifest)
    try:
        manifest["status"] = "training"
        write_json(path, manifest)
        code, elapsed = run_logged(train_command, output / "training.stdout.log")
        manifest.update(training_return_code=code, external_training_wall_s=elapsed)
        if code:
            raise RuntimeError(f"Official trainer exited with {code}")
        import torch

        checkpoint = torch.load(training / "last.pt", map_location="cpu", weights_only=False)
        saved_args = json.loads((training / "args.json").read_text())
        if saved_args != expected or checkpoint["args"] != expected:
            raise ValueError("Saved args do not exactly match original official parser")
        if checkpoint["iteration"] != expected["iterations"]:
            raise ValueError("Training did not complete all requested iterations")
        manifest.update(official_wall_time_s=checkpoint["wall_time"], final_iteration=checkpoint["iteration"],
                        checkpoint_sha256=digest(training / "last.pt"), all_saved_arguments_match_parser=True)
        del checkpoint
        if args.evaluate:
            manifest["status"] = "evaluating"
            write_json(path, manifest)
            code, elapsed = run_logged(eval_command, output / "evaluation.stdout.log")
            manifest.update(evaluation_return_code=code, external_evaluation_wall_s=elapsed)
            if code:
                raise RuntimeError(f"Official evaluator exited with {code}")
            manifest["evaluation_metrics_sha256"] = digest(evaluation / "metrics.json")
        manifest["source_after"] = identity()
        manifest["status"] = "complete" if args.evaluate else "complete_without_evaluation"
        write_json(path, manifest)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(path, manifest)
        raise


if __name__ == "__main__":
    main()
