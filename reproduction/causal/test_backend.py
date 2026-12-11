"""CPU checks for backend accounting, data isolation and simulator semantics."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from reproduction.causal import backend


def arguments(*extra):
    return backend.parser().parse_args(["--mode", "online", "--backend", "physics", "--ckpt", "unused.pt", "--out", "unused", *extra])


def test_preparation_is_unknown_until_measured_and_is_shared_between_arms():
    for arm in ("physics", "learned"):
        unknown = backend.preparation_accounting(None, 12.0, arm)
        assert unknown["training_seconds"] == 12
        assert unknown["training_plus_preparation_seconds"] is None
        known = backend.preparation_accounting(30.0, 12.0, arm)
        assert known["training_plus_preparation_seconds"] == 42
        assert known["amortized_training_plus_preparation_seconds"]["3"] == 22


def test_preparation_requires_a_provenance_source_and_finite_cost():
    with pytest.raises(ValueError, match="source"):
        backend.validate(arguments("--wm-preparation-seconds", "1"))
    with pytest.raises(ValueError, match="finite"):
        backend.validate(arguments("--wm-preparation-seconds", "nan", "--wm-preparation-source", "measured.json"))
    with pytest.raises(ValueError, match="requires --dataset"):
        backend.validate(arguments("--mode", "fixed"))


def test_dry_run_never_imports_simulator_or_creates_output(tmp_path, capsys):
    target = tmp_path / "output"
    backend.main(["--mode", "online", "--backend", "learned", "--ckpt", "absent", "--out", str(target), "--dry-run"])
    result = json.loads(capsys.readouterr().out)
    assert result["no_experiment_run"] is True
    assert not target.exists()


def test_training_prefix_never_includes_holdout_worlds_or_later_rows():
    raw = torch.arange(5 * 4 * 13).reshape(5, 4, 13)
    selected = backend.select_training_data({"meta": {"train_envs": 3}}, {"s": raw, "s1": raw + 1}, samples=6)
    assert selected["s"].shape == (2, 3, 13)
    assert torch.equal(selected["s"], raw[:2, :3])
    with pytest.raises(ValueError, match="whole training-world rows"):
        backend.select_training_data({"meta": {"train_envs": 3}}, {"s": raw}, samples=7)


def test_fixed_replay_preserves_terminating_step_but_masks_cross_reset():
    T, N = 4, 2
    data = {"s": torch.zeros(T, N, 13), "s1": torch.ones(T, N, 13), "u": torch.zeros(T, N, 4),
            "a_prev": torch.zeros(T, N, 4), "f": torch.zeros(T, N, dtype=torch.long),
            "done": torch.tensor([[False, False], [True, False], [False, False], [False, False]])}
    replay = backend.fill_replay(data, 8, "cpu")
    window = replay.windows_at(torch.tensor([0]), torch.tensor([0]), 4)
    assert window["mask"].tolist() == [[1.0, 1.0, 0.0, 0.0]]
    assert replay.size == T and replay.N == N


def test_tree_hash_checks_structure_dtype_and_values():
    value = {"x": torch.tensor([1.0, 2.0]), "optimizer": {"steps": 0}}
    assert backend.tree_sha256(value) == backend.tree_sha256({"optimizer": {"steps": 0}, "x": value["x"].clone()})
    assert backend.tree_sha256(value) != backend.tree_sha256({**value, "x": value["x"] + 1})
    assert backend.tree_sha256(value) != backend.tree_sha256({**value, "x": value["x"].double()})


def test_optimizer_counter_reports_executed_steps_instead_of_requested_iterations():
    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    opt = torch.optim.Adam([parameter], lr=0.1)
    assert backend.optimizer_step_counts(opt) == []
    parameter.square().sum().backward()
    opt.step()
    assert backend.optimizer_step_counts(SimpleNamespace(adam=opt)) == [1]
    opt.zero_grad(set_to_none=True)
    opt.step()  # no gradient: this call does not execute another parameter update
    assert backend.optimizer_step_counts(opt) == [1]


def test_collection_random_stream_advances_without_changing_learner_rng():
    torch.manual_seed(50)
    state = torch.get_rng_state().clone()
    collect = backend.IsolatedRandomCall(lambda: torch.rand(4), 100, device=None)
    first, second = collect(), collect()
    assert torch.equal(torch.get_rng_state(), state)
    assert not torch.equal(first, second)
    replay = backend.IsolatedRandomCall(lambda: torch.rand(4), 100, device=None)
    assert torch.equal(first, replay()) and torch.equal(second, replay())


def test_failed_worlds_do_not_make_success_conditional_accuracy_look_better():
    errors = {key: torch.tensor([[0.01, 100.0], [0.03, 200.0]]) for key in ("pos", "rot", "vel", "ang")}
    metrics = backend.evaluation_metrics(errors, torch.tensor([False, True]), torch.tensor([1, 2]), 0.01, settle=1)
    assert metrics["successes"] == 1
    assert metrics["success_rate"] == 0.5
    assert metrics["pos_mm"] == pytest.approx(20)
    assert metrics["all_worlds_pos_mm"] > 70_000
    assert metrics["pos_max_mm"] == pytest.approx(30)
    failed = backend.evaluation_metrics(errors, torch.tensor([True, True]), torch.tensor([1, 1]), 0.01)
    assert failed["pos_mm"] is None and failed["pos_max_mm"] is None
    assert backend.clean_json({"x": float("nan"), "y": float("inf")}) == {"x": None, "y": None}


class Translate(torch.nn.Module):
    def step(self, S, u):
        p, R, v, w = S
        return p + u[:, :3], R, v, w


def test_learned_backend_returns_pre_reset_transition_and_resets_only_ended_worlds():
    from ndm_gym.tasks.quadrotor_tracking import unflatten_state

    initial = torch.zeros(2, 13)
    initial[:, 3] = 1.0
    initial[1, 0] = 2.0
    resets = initial.clone()
    resets[:, 0] = torch.tensor([10.0, 20.0])
    reference = SimpleNamespace(next_frame=lambda f: f + 1)
    task = SimpleNamespace(ref=reference, termination=lambda S, f: S[0][:, 0] > 2.5)
    fixture = SimpleNamespace(task=task, ref=reference, N=2, device="cpu", episode=500, substeps=4,
                              f=torch.tensor([0, 3]), last=torch.tensor([10, 10]), state=lambda: initial.clone(),
                              _starts=lambda n: (torch.tensor([1, 5]), resets[:, :7], resets[:, 7:], torch.tensor([30, 30])))
    sim = backend.LearnedSim(fixture, Translate(), "plain")
    s1, term, done = sim.step_nosync(torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]]))
    assert term.tolist() == done.tolist() == [False, True]
    assert s1[:, 0].tolist() == [1.0, 3.0]  # transition target, before reset
    assert sim.state()[:, 0].tolist() == [1.0, 20.0]
    assert sim.f.tolist() == [1, 5]
    assert sim.last.tolist() == [10, 30]
    assert all(not x.requires_grad for x in unflatten_state(sim.state()))


def test_backend_training_controls_are_explicit_and_equal_for_both_arms():
    ck = {"config": {"controls": {"hidden": [32, 32]}}}
    physical = backend.training_args(arguments(), ck)
    learned = backend.training_args(arguments("--backend", "learned"), ck)
    assert vars(physical) == vars(learned)
    assert physical.pi_lr_mult == 1.0 and physical.wm_hidden == [32, 32]
    assert physical.algo == "supertrack" and physical.st_task_weights


def test_suite_shards_whole_pairs_and_alternates_backend_order():
    from reproduction.causal.backend_suite import paired_tasks

    shards = [paired_tasks((0, 1, 2), ("fixed", "online"), i, 2) for i in (0, 1)]
    assert all(len(part) == 3 for part in shards)
    assert {(seed, mode) for part in shards for seed, mode, arms in part} == {
        (seed, mode) for seed in (0, 1, 2) for mode in ("fixed", "online")}
    assert sum(arms[0] == "physics" for part in shards for seed, mode, arms in part) == 3
    assert all(set(arms) == {"physics", "learned"} for part in shards for seed, mode, arms in part)


def test_preparation_parser_rejects_historical_checkpoint_clock(tmp_path):
    from reproduction.causal.backend_suite import preparation_record

    ck = tmp_path / "last.pt"
    ck.write_bytes(b"checkpoint")
    record = tmp_path / "preparation.json"
    record.write_text(json.dumps({"status": "complete", "official_checkpoint_wall_s": 100}))
    with pytest.raises(ValueError, match="external training wall"):
        preparation_record(tmp_path, None, ck)
    record.write_text(json.dumps({"status": "complete", "external_training_wall_s": 200,
                                  "checkpoint_sha256": backend.file_sha256(ck), "device": {"gpu_name": "test server"}}))
    assert preparation_record(tmp_path, None, ck)["external_training_wall_s"] == 200


def test_suite_completed_commands_skip_and_failed_attempts_are_retained(tmp_path):
    from reproduction.causal.backend_suite import invoke

    output, records = tmp_path / "run", tmp_path / "commands"
    script = ("from pathlib import Path; p=Path(" + repr(str(output)) + "); p.mkdir(); "
              "(p/'metrics.json').write_text('{}'); (p/'last.pt').write_bytes(b'checkpoint')")
    argv = [sys.executable, "-c", script]
    assert invoke(argv, "test", records, output)["status"] == "complete"
    record_before = (records / "test.json").read_bytes()
    assert invoke(argv, "test", records, output)["status"] == "skipped_complete"
    assert (records / "test.json").read_bytes() == record_before
    failed = [sys.executable, "-c", "raise SystemExit(4)"]
    with pytest.raises(RuntimeError, match="failed"):
        invoke(failed, "failed", records, tmp_path / "absent")
    with pytest.raises(FileExistsError, match="retained"):
        invoke(failed, "failed", records, tmp_path / "absent")


def test_full_and_compact_physical_evidence_are_independently_audited(tmp_path):
    import math
    import numpy as np
    from reproduction.causal.analysis_backend import verify_flight, verify_compact_flight

    state = np.zeros((4, 2, 13), np.float32)
    state[:, :, 3] = 1
    state[:, 0, 0] = [.01, .02, .03, .04]
    state[:, 1, 0] = [0, .5, 1.5, 2]
    p = np.abs(state[:, :, 0])
    r = np.full_like(p, np.arccos(1 - 1e-6))
    zeros = np.zeros_like(p)
    errors = {"pos": torch.from_numpy(p), "rot": torch.from_numpy(r), "vel": torch.from_numpy(zeros), "ang": torch.from_numpy(zeros)}
    reported = backend.evaluation_metrics(errors, torch.tensor([False, True]), torch.tensor([3, 2]), .01)
    full, compact = tmp_path / "full.npz", tmp_path / "compact.npz"
    np.savez(full, state=state, failed=np.array([False, True]), until=np.array([3, 2]), reference_p=np.zeros((4, 3)),
             reference_R=np.tile(np.eye(3), (4, 1, 1)), reference_v=np.zeros((4, 3)), reference_w=np.zeros((4, 3)),
             pos_error=p, rot_error=r, vel_error=zeros, ang_error=zeros, control_dt=.01, termination_position_m=1.)
    np.savez(compact, position_distance_m=p, success=np.array([True, False]), until_step=np.array([3, 2]),
             initial_states=state[0], control_dt=.01, termination_position_m=1.)
    reported.update(trajectory_sha256=backend.file_sha256(full), compact_trajectory_sha256=backend.file_sha256(compact),
                    initial_state_sha256=backend.tree_sha256(torch.from_numpy(state[0])))
    assert verify_flight(full, reported)["recomputed"]["pos_mm"] == pytest.approx(25)
    assert verify_compact_flight(compact, reported)["recomputed"]["success_rate"] == .5
    reported["flown_s"] = 0  # valid file hashes cannot excuse an altered summary value
    with pytest.raises(ValueError, match="flown_s"):
        verify_compact_flight(compact, reported)
