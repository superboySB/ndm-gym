"""Checks for relocation and posthoc target rules; no simulator or experiments."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("evidence", Path(__file__).with_name("evidence.py"))
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def point(iteration, error=10., success=1.):
    return {"iteration": iteration, "policy": {"pos_mm": error, "success_rate": success},
            "true_transitions_including_warmup": (iteration + 32) * 2048, "trainer_seconds": 12.}


def test_relocation_uses_stable_anchor_in_any_prefix():
    assert evidence.relocate("/unrelated/archive/official_native/config/seed0/training/last.pt") == (
        evidence.EVIDENCE / "native/config/seed0/training/last.pt")
    assert evidence.relocate("/unrelated/data/flight-01a-ellipse.npz") == (
        evidence.REP / "data/drone_racing/flight-01a-ellipse.npz")


def test_unknown_historical_path_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        evidence.relocate("/unrelated/private/source/model.pt")


def test_target_requires_full_500_iteration_hold_and_resets_on_failure():
    points = [point(i) for i in range(50, 851, 50)]
    points[3] = point(200, error=20.)  # strict <20, so previous streak is interrupted
    result = evidence.held_target(points)
    assert result["first_pass_iteration"] == 50
    assert result["start_iteration"] == 250
    assert result["confirmation_iteration"] == 750
    assert result["transitions_including_warmup"] == (250 + 32) * 2048


def test_zero_success_undefined_error_never_counts_as_target():
    result = evidence.held_target([point(i, error=None, success=0.) for i in range(50, 1501, 50)])
    assert result == {"first_pass_iteration": None, "start_iteration": None}
