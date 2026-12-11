"""CPU-only read-only audit of executed fixed-study budgets and frozen norms.

Run after all eighteen WM and thirty-six actor checkpoints have been fetched:
  python -m reproduction.causal.audit_fixed_checkpoints \
    --root outputs/causal-20261211 --out outputs/causal-20261211/fixed-checkpoint-audit.json

Checkpoints are trusted outputs of this repository and are loaded on CPU. This
does not fit models, evaluate policies, or change any saved experiment file.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from .protocol import SAMPLE_BUDGETS, SEEDS, file_hash, state_hash


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def optimizer_counts(saved, expected, label):
    """Every optimized parameter must have participated in the declared steps."""
    declared = {index for group in saved["param_groups"] for index in group["params"]}
    states = saved["state"]
    if expected == 0:
        require(not states, f"Unused optimizer has state: {label}")
        return {"step_counts": [], "parameters_with_state": 0, "declared_parameters": len(declared), "expected_step_calls": 0}
    require(declared and set(states) == declared, f"Optimizer is missing parameter states: {label}")
    counts = []
    for index, state in states.items():
        value = state.get("step")
        require(value is not None, f"Missing Adam step count: {label} parameter {index}")
        number = float(value.item()) if torch.is_tensor(value) else float(value)
        require(number.is_integer() and int(number) == expected,
                f"Executed Adam steps differ: {label} parameter {index}: {number} != {expected}")
        counts.append(int(number))
    return {"step_counts": sorted(set(counts)), "parameters_with_state": len(states),
            "declared_parameters": len(declared), "expected_step_calls": expected}


def norm_counts(state, names, samples, label):
    result = {}
    for name in names:
        value = state[name + ".count"]
        require(torch.is_tensor(value) and value.numel() == 1 and bool(torch.isfinite(value)), f"Invalid normalizer count: {label}/{name}")
        count = float(value.item())
        require(count == samples, f"Normalizer used a different real-data budget: {label}/{name}: {count} != {samples}")
        result[name] = int(count)
    return result


def load(directory, stage):
    config, metrics = read(directory / "config.json"), read(directory / "metrics.json")
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    require(config["stage"] == stage, f"Unexpected stage: {directory}")
    require(canonical(checkpoint["config"]) == canonical(config), f"Checkpoint/config.json differ: {directory}")
    return config, metrics, checkpoint


def audit_wm(directory, expected_updates=1000):
    config, metrics, ck = load(directory, "wm")
    c, samples = config["controls"], config["samples"]
    require(c["wm_updates"] == ck["iteration"] == expected_updates, f"World-model update budget differs: {directory}")
    require(state_hash(ck["wm"]) == metrics["final_wm_sha256"], f"Saved WM differs from reported final model: {directory}")
    names = ["in_norm", "out_norm"] + (["err_norm"] if config["kind"] == "accel" else [])
    counts = {"wm": norm_counts(ck["wm"], names, samples, str(directory)),
              "initial_actor": norm_counts(ck["pi"], ["norm"], samples, str(directory))}
    return {"seed": config["seed"], "samples": samples, "kind": config["kind"],
            "checkpoint_sha256": file_hash(directory / "last.pt"), "model_state_sha256": metrics["final_wm_sha256"],
            "optimizer": optimizer_counts(ck["opt_wm"], expected_updates, str(directory)), "normalizer_counts": counts}


def audit_actor(directory, expected_updates=1000):
    config, metrics, ck = load(directory, "actor")
    c, samples = config["controls"], config["samples"]
    require(c["actor_updates"] == ck["iteration"] == metrics["actor_updates"] == expected_updates,
            f"Actor update budget differs: {directory}")
    require(state_hash(ck["pi"]) == metrics["final_pi_sha256"], f"Saved actor differs from reported final model: {directory}")
    require(state_hash(ck["wm"]) == metrics["frozen_wm_sha256"] == config["hashes"]["frozen_wm"],
            f"Saved frozen world model differs: {directory}")
    require((c["critic_epochs"], c["critic_minibatches"]) == (5, 4), f"Frozen critic fitting budget differs: {directory}")
    critic_steps = expected_updates * c["critic_epochs"] * c["critic_minibatches"] if config["critic"] == "on" else 0
    names = ["in_norm", "out_norm"] + (["err_norm"] if config["kind"] == "accel" else [])
    counts = {"wm": norm_counts(ck["wm"], names, samples, str(directory)),
              "actor": norm_counts(ck["pi"], ["norm"], samples, str(directory)),
              "critic": norm_counts(ck["critic"], ["norm"], samples, str(directory))}
    return {"seed": config["seed"], "samples": samples, "kind": config["kind"], "critic": config["critic"],
            "checkpoint_sha256": file_hash(directory / "last.pt"), "actor_state_sha256": metrics["final_pi_sha256"],
            "actor_optimizer": optimizer_counts(ck["opt_pi"], expected_updates, str(directory)),
            "critic_optimizer": optimizer_counts(ck["opt_v"], critic_steps, str(directory)), "normalizer_counts": counts}


def audit(root, wm_updates=1000, actor_updates=1000):
    root = Path(root)
    expected_wm = {(s, n, k) for s in SEEDS for n in SAMPLE_BUDGETS for k in ("accel", "increment")}
    expected_actor = {(*key, critic) for key in expected_wm for critic in ("off", "on")}
    wm_dirs, actor_dirs, missing = {}, {}, []
    for key in sorted(expected_wm):
        seed, samples, kind = key
        directory = root / f"fixed/wm/s{seed}/n{samples}/{kind}"
        if all((directory / name).is_file() for name in ("config.json", "metrics.json", "last.pt")):
            wm_dirs[key] = directory
        else:
            missing.append(str(directory))
    for key in sorted(expected_actor):
        seed, samples, kind, critic = key
        directory = root / f"fixed/actor/s{seed}/n{samples}/{kind}/{critic}"
        if all((directory / name).is_file() for name in ("config.json", "metrics.json", "last.pt")):
            actor_dirs[key] = directory
        else:
            missing.append(str(directory))
    require(not missing, "Full matrix is required before checkpoint audit:\n" + "\n".join(missing))
    wm_rows = [audit_wm(path, wm_updates) for _, path in sorted(wm_dirs.items())]
    actor_rows = [audit_actor(path, actor_updates) for _, path in sorted(actor_dirs.items())]
    return {"schema": "quadrotor-fixed-checkpoint-budget-audit-v1", "status": "passed", "cpu_only": True,
            "python": platform.python_version(), "torch": torch.__version__, "root": str(root),
            "auditor_sha256": file_hash(Path(__file__)), "wm_checkpoints": len(wm_rows), "actor_checkpoints": len(actor_rows),
            "wm_optimizer_calls_verified": len(wm_rows) * wm_updates,
            "actor_optimizer_calls_verified": len(actor_rows) * actor_updates,
            "critic_optimizer_calls_verified": sum(row["critic_optimizer"]["expected_step_calls"] for row in actor_rows),
            "normalizer_semantics": "Each fitted count equals only its allowed real-data prefix; all actor/critic/WM normalizers remain frozen during actor training.",
            "wm": wm_rows, "actor": actor_rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/causal-20261211"))
    p.add_argument("--out", type=Path)
    p.add_argument("--expected-wm-updates", type=int, default=1000)
    p.add_argument("--expected-actor-updates", type=int, default=1000)
    args = p.parse_args()
    result = audit(args.root, args.expected_wm_updates, args.expected_actor_updates)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.exists():
            require(read(args.out) == result, f"Refusing to overwrite a different audit record: {args.out}")
        else:
            with args.out.open("x") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("wm", "actor")}, indent=2))


if __name__ == "__main__":
    main()
