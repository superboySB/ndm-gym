"""Evidence checks must catch corrupted metrics and preserve failed-flight nulls."""
import numpy as np
import pytest
import torch

from reproduction.causal.analyze import flight_evidence
from reproduction.causal.protocol import state_hash


def fixture(tmp_path, success):
    # Different worlds make conditional and unconditional metrics distinguishable.
    distances = np.broadcast_to(np.array([.01, .09], dtype=np.float32), (1735, 2)).copy()
    starts = np.zeros((2, 13), dtype=np.float32)
    until = np.full(2, 1734, dtype=np.int64)
    for world, ok in enumerate(success):
        if not ok:
            distances[100:, world] = 1.1
            until[world] = 100
    np.savez(tmp_path / "evaluation.npz", position_distance_m=distances, success=success,
             until_step=until, initial_states=starts, control_dt=.01)
    return {"success_rate": float(np.mean(success)), "flown_s": float(until.mean() * .01),
            "pos_mm_success_only": float(distances[:, success].mean() * 1000) if np.any(success) else None,
            "pos_mm_all_rollouts": float(distances.mean() * 1000),
            "initial_states_sha256": state_hash({"s0": torch.from_numpy(starts)})}


def test_independent_reconstruction_uses_success_mask(tmp_path):
    reported = fixture(tmp_path, np.array([True, False]))
    evidence = flight_evidence(tmp_path, reported)
    assert evidence["recomputed"]["pos_mm_success_only"] == pytest.approx(10)
    assert evidence["recomputed"]["pos_mm_all_rollouts"] > 500
    assert evidence["worlds"] == 2


def test_zero_success_is_undefined_not_zero_error(tmp_path):
    reported = fixture(tmp_path, np.array([False, False]))
    assert flight_evidence(tmp_path, reported)["recomputed"]["pos_mm_success_only"] is None


def test_corrupted_report_is_rejected(tmp_path):
    reported = fixture(tmp_path, np.array([True, False]))
    reported["pos_mm_success_only"] = 0
    with pytest.raises(ValueError, match="Independent metric mismatch"):
        flight_evidence(tmp_path, reported)


def test_corrupted_saved_success_is_rejected(tmp_path):
    reported = fixture(tmp_path, np.array([True, False]))
    path = tmp_path / "evaluation.npz"
    with np.load(path) as raw:
        changed = dict(raw)
    changed["success"] = np.ones(2, dtype=bool)
    np.savez(path, **changed)
    with pytest.raises(ValueError, match="Saved success/survival disagree"):
        flight_evidence(tmp_path, reported)
