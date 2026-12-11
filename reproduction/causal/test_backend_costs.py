"""Independent accounting checks for the post-run derived ledger."""

import json

import pytest

from reproduction.causal.backend_costs import build_ledger


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root):
    put(root / "preparation/preparation.json", {"status": "complete", "training_return_code": 0,
        "external_training_wall_s": 100., "external_evaluation_wall_s": 7.})
    put(root / "commands/collect-s0.json", {"status": "complete", "returncode": 0, "subprocess_wall_s": 11.})
    for index, mode in enumerate(("fixed", "online")):
        warmups = []
        for arm, cache, train in (("physics", 20., 80.), ("learned", 10., 40.)):
            tag = f"warmup-shard{index}-{mode}-{arm}"
            put(root / "backend/commands" / f"{tag}.json", {"status": "complete", "returncode": 0, "subprocess_wall_s": cache})
            warmups.append({"tag": tag, "mode": mode, "backend": arm, "subprocess_wall_s": cache})
            put(root / "backend" / mode / "seed0" / arm / "metrics.json", {
                "all_requested_updates_executed": True, "timing": {"shared_initial_wm_preparation_seconds": 100.,
                    "training_seconds": train, "training_plus_preparation_seconds": train + 100.,
                    "independent_physical_evaluation_seconds": 3., "forward_benchmark_seconds": 2.}})
            put(root / "backend/commands" / f"{mode}-s0-{arm}.json", {
                "status": "complete", "returncode": 0, "subprocess_wall_s": train + 6.})
        put(root / "backend" / f"cache-warmup-shard{index}.json", {"skipped": False, "warmups": warmups})


def test_full_pipeline_keeps_diagnostics_separate_and_deduplicates_shared_costs(tmp_path):
    fixture(tmp_path)
    ledger = build_ledger(tmp_path, allow_partial=True)
    rows = {(row["mode"], row["backend"]): row for row in ledger["rows"]}
    fixed = rows["fixed", "physics"]
    assert fixed["fixed_replay_generation_seconds"] == 11
    assert fixed["standalone_pipeline_without_diagnostics_seconds"] == 211
    assert fixed["standalone_pipeline_full_subprocess_without_diagnostics_seconds"] == 212
    assert fixed["standalone_pipeline_including_diagnostics_seconds"] == 224
    assert rows["online", "physics"]["fixed_replay_generation_seconds"] == 0
    assert rows["online", "physics"]["standalone_pipeline_without_diagnostics_seconds"] == 200
    # Teacher/validation/data/cache/formal subprocesses: 100 + 7 + 11 + 60 + 264.
    assert ledger["actual_backend_study_spend"]["known_total_seconds"] == 442
    assert not ledger["complete"]
    with pytest.raises(ValueError, match="missing formal costs"):
        build_ledger(tmp_path)


def test_failed_or_unknown_preparation_is_never_charged_as_zero(tmp_path):
    fixture(tmp_path)
    put(tmp_path / "commands/collect-s0.json", {"status": "failed", "returncode": 1, "subprocess_wall_s": 11.})
    with pytest.raises(ValueError, match="incomplete command cost"):
        build_ledger(tmp_path, allow_partial=True)
