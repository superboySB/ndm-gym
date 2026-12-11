"""CPU-only safety checks for the recording wrapper, never algorithm training."""
from __future__ import annotations

import json
import sys

import pytest

from reproduction import train


@pytest.mark.parametrize("config,extra,mode", [
    ("quadrotor-supermimic-fast", [], "official_named_recipe"),
    ("quadrotor-supermimic-accurate", ["--keep-checkpoints"], "official_logging_variant"),
])
def test_dry_run_resolves_official_recipe_without_starting_a_process(tmp_path, monkeypatch, capsys, config, extra, mode):
    output = tmp_path / "must-not-be-created"
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", config, "--dry-run",
                                    "--output", str(output), "--data-dir", str(tmp_path / "absent-data"), *extra])
    monkeypatch.setattr(train, "identity", lambda: {"protected_files_match_base": True})

    def forbidden(*args, **kwargs):
        pytest.fail("A dry-run must never start training or evaluation")

    monkeypatch.setattr(train, "run_logged", forbidden)
    train.main()
    value = json.loads(capsys.readouterr().out)
    assert value["no_experiment_run"] is True
    assert value["parsed_official_args"]["algo"] == "supermimic"
    assert value["mode"] == mode
    if extra:
        assert set(value["argument_differences"]) == {"ckpt_keep"}
    assert not output.exists()


def test_identity_cannot_be_overridden_through_extra_arguments(tmp_path):
    args = train.parser().parse_args(["--config", "quadrotor-supertrack-fast", "--extra", "--seed=99"])
    with pytest.raises(ValueError, match="identity"):
        train.official_arguments(args, tmp_path, tmp_path / "training")


def test_existing_results_are_refused_before_training(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "flight-01a-ellipse.npz").write_bytes(b"placeholder; never loaded")
    output = tmp_path / "existing-results"
    output.mkdir()
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "quadrotor-supertrack-fast", "--output", str(output),
                                    "--data-dir", str(data)])
    monkeypatch.setattr(train, "identity", lambda: {"protected_files_match_base": True})

    def forbidden(*args, **kwargs):
        pytest.fail("Existing results must be rejected before a training process starts")

    monkeypatch.setattr(train, "run_logged", forbidden)
    with pytest.raises(FileExistsError, match="overwrite"):
        train.main()
