"""Check original quadrotor implementation against pinned upstream Git objects.

New documentation, results, a branch commit, and a dirty index are allowed.
Changing any protected official implementation file fails the check.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "f74be5a8284c10dde2dbdd206acd974456430d71"
SOURCE_FILES = (
    "pyproject.toml", "ndm_gym/train_quadrotor.py", "ndm_gym/evaluate_quadrotor.py",
    "ndm_gym/train.py", "ndm_gym/configs.py", "ndm_gym/buffer.py",
    "ndm_gym/algos/quadrotor_algos.py", "ndm_gym/algos/hand_fast.py",
    "ndm_gym/algos/common.py", "ndm_gym/algos/blinkmimic.py", "ndm_gym/algos/supertrack.py",
    "ndm_gym/policies/quadrotor_policy.py", "ndm_gym/policies/critic.py",
    "ndm_gym/worldmodels/quadrotor.py", "ndm_gym/tasks/quadrotor_tracking.py",
    "ndm_gym/robots/quadrotor.py", "ndm_gym/sim/rigid/quadrotor_sim.py",
    "ndm_gym/motion/sources/drone_racing.py", "ndm_gym/core/normalizer.py",
    "ndm_gym/core/nets.py", "ndm_gym/core/rotations.py", "ndm_gym/core/muon.py",
)


def git(*arguments: str, root: Path = ROOT) -> bytes:
    return subprocess.check_output(["git", "-c", f"safe.directory={root}", "-C", str(root), *arguments])


def identity(root: Path = ROOT) -> dict:
    hashes, changed = {}, []
    for name in SOURCE_FILES:
        expected = git("show", f"{BASE_COMMIT}:{name}", root=root)
        actual = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(actual).hexdigest()
        if actual != expected:
            changed.append(name)
    if changed:
        raise ValueError("Official implementation differs from pinned upstream: " + ", ".join(changed))
    return {"base_commit": BASE_COMMIT, "checkout_commit": git("rev-parse", "HEAD", root=root).decode().strip(),
            "protected_files_match_base": True, "protected_files": len(SOURCE_FILES), "source_sha256": hashes,
            "source_root": str(root)}


def main() -> None:
    if not Path("/.dockerenv").is_file():
        raise RuntimeError("Run through reproduction/run.sh verify (Docker required)")
    print(json.dumps(identity(), indent=2))


if __name__ == "__main__":
    main()
