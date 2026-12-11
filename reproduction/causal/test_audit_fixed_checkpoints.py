"""CPU tests of independent optimizer-step and prefix-statistics checks."""

import pytest
import torch

from reproduction.causal.audit_fixed_checkpoints import norm_counts, optimizer_counts


def test_optimizer_requires_every_parameter_and_actual_requested_count():
    saved = {"param_groups": [{"params": [0, 1]}], "state": {0: {"step": torch.tensor(1000.)}, 1: {"step": torch.tensor(1000.)}}}
    assert optimizer_counts(saved, 1000, "actor")["step_counts"] == [1000]
    saved["state"][1]["step"] = torch.tensor(999.)
    with pytest.raises(ValueError, match="Executed"):
        optimizer_counts(saved, 1000, "actor")
    del saved["state"][1]
    with pytest.raises(ValueError, match="missing"):
        optimizer_counts(saved, 1000, "actor")


def test_disabled_critic_has_no_executed_optimizer_state():
    saved = {"param_groups": [{"params": [0, 1]}], "state": {}}
    assert optimizer_counts(saved, 0, "critic")["parameters_with_state"] == 0
    saved["state"][0] = {"step": torch.tensor(1.)}
    with pytest.raises(ValueError, match="Unused"):
        optimizer_counts(saved, 0, "critic")


def test_normalizer_count_cannot_use_the_larger_prefix():
    state = {"norm.count": torch.tensor(131072.)}
    assert norm_counts(state, ["norm"], 131072, "actor") == {"norm": 131072}
    state["norm.count"] = torch.tensor(1048576.)
    with pytest.raises(ValueError, match="different real-data budget"):
        norm_counts(state, ["norm"], 131072, "actor")
