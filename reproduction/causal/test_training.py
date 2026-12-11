"""CPU invariants of the interventions; these do not launch GPU experiments."""

import pytest
import torch

from ndm_gym.robots.quadrotor import QuadrotorSpec
from ndm_gym.tasks.quadrotor_tracking import QuadReference, QuadTask, flatten_state

from reproduction.causal.protocol import SCHEMA, Controls, DatasetReplay, schedule, schedule_hash, state_hash
from reproduction.causal.training import ControlledActor, init_policy, initialize, parser, wm_loss, wm_metrics


@pytest.fixture
def setup():
    torch.manual_seed(7)
    frames, steps, worlds = 100, 12, 4
    R = torch.eye(3).expand(frames, 3, 3).clone()
    p = torch.zeros(frames, 3)
    p[:, 2] = 1
    ref = QuadReference(p, R, torch.zeros(frames, 3), torch.zeros(frames, 3),
                        torch.full((frames,), QuadrotorSpec().weight), torch.zeros(frames, dtype=torch.long),
                        torch.full((frames,), frames - 1, dtype=torch.long))
    task = QuadTask(ref, QuadrotorSpec())
    f = torch.arange(steps)[:, None].expand(steps, worlds)
    s = flatten_state(ref.state(f)).clone()
    s[..., :3] += 0.01 * torch.randn(steps, worlds, 3)
    # A continuous, mildly moving synthetic transition pool; no simulator needed.
    s1 = s.clone()
    s1[..., 0] += 0.001
    s1[..., 7] += 0.1
    tensors = {"s": s, "s1": s1, "u": task.setpoint(torch.zeros(steps, worlds, 4), f),
               "a_prev": torch.zeros(steps, worlds, 4), "f": f, "done": torch.zeros(steps, worlds, dtype=torch.bool)}
    controls = Controls(hidden=(8, 8), wm_updates=2, actor_updates=2, wm_batch=2, actor_batch=2,
                        wm_window=2, horizon=2, critic_epochs=1, critic_minibatches=1)
    data = {"meta": {"schema": SCHEMA, "seed": 0, "train_envs": 3, "test_envs": 1, "steps": steps,
                     "substeps": 4}, "tensors": tensors, "initial_pi": init_policy(0, controls, "cpu").state_dict()}
    return data, task, controls


def test_prefix_normalizers_and_initialization_match(setup):
    data, task, controls = setup
    replay = DatasetReplay(data, 18)
    a, pi_a, hash_a = initialize(data, replay, task, controls, "accel", "cpu")
    b, pi_b, hash_b = initialize(data, replay, task, controls, "increment", "cpu")
    assert hash_a == hash_b
    assert float(pi_a.norm.count) == 18
    assert float(a.in_norm.count) == 18
    assert state_hash(pi_a.state_dict()) == state_hash(pi_b.state_dict())
    # Out-of-budget data must not enter any fitted statistics.
    data["tensors"]["s"][6:, :, 7] += 1000
    c, pi_c, hash_c = initialize(data, replay, task, controls, "accel", "cpu")
    assert hash_a == hash_c
    assert state_hash(c.in_norm.state_dict()) == state_hash(a.in_norm.state_dict())


def test_schedules_and_termination_mask(setup):
    data, _, _ = setup
    replay = DatasetReplay(data, 18)
    data["tensors"]["done"][1, 0] = True
    w = replay.windows(torch.tensor([0, 2]), torch.tensor([0, 1]), 4)
    assert w["mask"].tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]
    indices = schedule(42, 2, 3, 6, 3, 2)
    torch.randn(100)
    assert schedule_hash(indices) == schedule_hash(schedule(42, 2, 3, 6, 3, 2))
    with pytest.raises(ValueError):
        DatasetReplay(data, 17)
    assert DatasetReplay(data, split="test").worlds == 1


@pytest.mark.parametrize("kind", ("accel", "increment"))
def test_updates_are_finite_and_actor_leaves_model_frozen(setup, kind):
    data, task, controls = setup
    replay = DatasetReplay(data, 18)
    wm, pi, _ = initialize(data, replay, task, controls, kind, "cpu")
    w = replay.windows(torch.tensor([0, 2]), torch.tensor([0, 1]), 2)
    loss = wm_loss(wm, w["s"][:, 0], w["u"], w["s1"], w["mask"])
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in wm.parameters() if p.grad is not None)
    before = state_hash(wm.state_dict())
    actor = ControlledActor(wm, pi, task, controls, True, 0, "cpu")
    result = actor.update(replay.starts(torch.tensor([0, 2]), torch.tensor([0, 1])), 19)
    assert all(torch.isfinite(x) for x in result)
    assert state_hash(wm.state_dict()) == before
    metrics = wm_metrics(wm, DatasetReplay(data, split="test"), 0, batch=2, horizons=(1, 8))
    assert metrics["horizons"]["1"]["valid_worlds"] == 2


def test_critic_switch_only_changes_terminal_term_before_training(setup):
    data, task, controls = setup
    replay = DatasetReplay(data, 18)
    wm, pi, _ = initialize(data, replay, task, controls, "accel", "cpu")
    starts = replay.starts(torch.tensor([0, 2]), torch.tensor([0, 1]))
    off = ControlledActor(wm, pi, task, controls, False, 0, "cpu")
    on = ControlledActor(wm, pi, task, controls, True, 0, "cpu")
    a, b = off._rollout(*starts), on._rollout(*starts)
    assert all(torch.equal(x, y) for x, y in zip(a[1:], b[1:], strict=True))
    assert not torch.equal(a[0], b[0])
    on.critic.net[-1].weight.data.zero_()
    on.critic.net[-1].bias.data.zero_()
    assert torch.equal(a[0], on._rollout(*starts)[0])


def test_cli_controls_and_checkpoint_alias():
    p = parser()
    args = p.parse_args(["collect", "--checkpoint", "x.pt", "--out", "y.pt", "--seed", "0"])
    assert args.behavior_ckpt == "x.pt"
    args = p.parse_args(["wm", "--dataset", "data.pt", "--samples", "131072", "--kind", "accel", "--out", "wm"])
    assert args.horizon == Controls().horizon


def test_cpu_checkpoint_round_trip(setup, tmp_path, monkeypatch):
    """The persisted WM/actor CLI schemas work together without a simulator."""
    from reproduction.causal import training

    data, task, controls = setup
    data["meta"].update(goal_frames=5, goal_stride=5, flight=["synthetic"], data_dir="unused")
    dataset = tmp_path / "dataset.pt"
    torch.save(data, dataset)
    monkeypatch.setattr(training, "configured_task", lambda *args: task)
    monkeypatch.setattr(training, "build", lambda *args, **kwargs: (None, None, task))
    p = parser()
    args = p.parse_args(["wm", "--dataset", str(dataset), "--samples", "18", "--kind", "accel",
                         "--out", str(tmp_path / "wm"), "--device", "cpu", "--hidden", "8", "8",
                         "--wm-updates", "1", "--actor-updates", "1", "--wm-batch", "2", "--actor-batch", "2",
                         "--wm-window", "2", "--horizon", "2", "--critic-epochs", "1", "--critic-minibatches", "1"])
    training.train_wm(args)
    checkpoint = tmp_path / "wm" / "last.pt"
    saved = torch.load(checkpoint, weights_only=False)
    for arm in ("off", "on"):
        args = p.parse_args(["actor", "--wm-ckpt", str(checkpoint), "--critic", arm,
                             "--out", str(tmp_path / arm), "--device", "cpu", "--skip-eval"])
        training.train_actor(args)
        actor = torch.load(tmp_path / arm / "last.pt", weights_only=False)
        assert state_hash(actor["wm"]) == state_hash(saved["wm"])
        assert actor["metrics"]["policy"] is None
        assert actor["config"]["hashes"]["actor_initial"] == saved["config"]["hashes"]["initial_pi"]
