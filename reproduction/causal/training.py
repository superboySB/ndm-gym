"""Fixed-data, paired 2 x 2 world-model/terminal-critic quadrotor study.

Commands (from the repository root):
  python -m reproduction.causal.training collect --behavior-ckpt ... --out data.pt --seed 0
  python -m reproduction.causal.training wm --dataset data.pt --samples 131072 --kind accel --out wm
  python -m reproduction.causal.training actor --wm-ckpt wm/last.pt --critic on --out actor_on

Run all seeds 0,1,2, sample budgets and both model kinds, then both critic arms
from each frozen WM checkpoint. Optimizer-step budgets are fixed, not wall time.
The behavior checkpoint's original training cost is reported separately.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from ndm_gym.algos.common import set_requires_grad
from ndm_gym.policies.critic import Critic
from ndm_gym.policies.quadrotor_policy import QuadPolicy
from ndm_gym.tasks.quadrotor_tracking import GOAL_FRAME_DIM, OBS_DIM, unflatten_state
from ndm_gym.train_quadrotor import build
from ndm_gym.worldmodels.quadrotor import QuadWorldModel

from .protocol import (
    SCHEMA, Controls, DatasetReplay, atomic_save, cpu_state, file_hash,
    load_dataset, schedule, schedule_hash, state_hash, write_json,
)


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def runtime(device):
    result = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda, "device": str(device),
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "actor_hidden": [512, 256, 128], "optimizer": "AdamW", "dtype": "float32"}
    if torch.device(device).type == "cuda":
        result["gpu"] = torch.cuda.get_device_name(device)
    return result


def new_output(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"refusing to overwrite nonempty experiment directory: {path}")
    return path


def configured_task(meta, device):
    return build(meta["flight"], meta["data_dir"], device, goal_stride=meta["goal_stride"])[2]


def init_policy(seed, controls, device):
    # Its RNG is independent of WM output dimensions and the behavior policy.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(100_000 + seed)
        return QuadPolicy(OBS_DIM, GOAL_FRAME_DIM * controls.goal_frames).to(device)


@torch.no_grad()
def fit_normalizers(wm, pi, replay, task, controls, chunk=32):
    """Fit once on the permitted training prefix, then freeze all statistics."""
    for start in range(0, replay.steps, chunk):
        rows = {k: v[start : start + chunk] for k, v in replay.tensors.items()}
        S, S1 = unflatten_state(rows["s"]), unflatten_state(rows["s1"])
        wm.in_norm.update(wm.inputs(S, rows["u"]))
        wm.out_norm.update(wm.targets(S, S1))
        if wm.err_norm is not None:
            wm.err_norm.update(wm.increments(S, S1))
        pi.norm.update(task.critic_features(S, rows["f"], rows["a_prev"], controls.goal_frames))


def initialize(data, replay, task, controls, kind, device):
    seed = data["meta"]["seed"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(200_000 + seed)
        wm = QuadWorldModel(hidden=controls.hidden, kind=kind, substeps=data["meta"]["substeps"]).to(device)
    pi = init_policy(seed, controls, device)
    pi.load_state_dict(data["initial_pi"])
    fit_normalizers(wm, pi, replay, task, controls)
    # Dimension-changing output layers are zero in both arms. Hidden tensors match exactly.
    backbone = {k: v for k, v in wm.net.state_dict().items() if not k.startswith(f"{len(wm.net) - 1}.")}
    error_norm = wm.err_norm if wm.err_norm is not None else wm.out_norm
    hashes = {"wm_backbone_initial": state_hash(backbone), "initial_pi": state_hash(pi.state_dict()),
              "wm_input_norm": state_hash(wm.in_norm.state_dict()), "wm_error_norm": state_hash(error_norm.state_dict())}
    return wm, pi, hashes


def wm_loss(wm, s0, commands, truth, mask):
    S, loss = unflatten_state(s0), torch.zeros((), device=s0.device)
    for t in range(commands.shape[1]):
        S = wm.step(S, commands[:, t])
        error = wm.error(S, unflatten_state(truth[:, t])).square().mean(-1)
        loss = loss + (error * mask[:, t]).mean()
    return loss


@torch.no_grad()
def wm_metrics(wm, replay, seed, batch=512, horizons=(1, 8, 32, 64)):
    horizons = tuple(h for h in horizons if h <= replay.steps)
    indices = schedule(600_000 + seed, 1, batch, replay.steps, replay.worlds, max(horizons))
    dev = replay.tensors["s"].device
    w = replay.windows(*(x[0].to(dev) for x in indices), max(horizons))
    S, result = unflatten_state(w["s"][:, 0]), {}
    for t in range(max(horizons)):
        S = wm.step(S, w["u"][:, t])
        if t + 1 in horizons:
            real = unflatten_state(w["s1"][:, t])
            valid = w["mask"][:, t].bool()
            increment_error = wm.increments(real, S)
            err = [torch.linalg.vector_norm(x, dim=-1) for x in increment_error.split(3, -1)]
            result[str(t + 1)] = {"valid_worlds": int(valid.sum()), **{
                name: float(x[valid].mean()) if bool(valid.any()) else None
                for name, x in zip(("pos_m", "rot_rad", "vel_m_s", "ang_rad_s"), err, strict=True)}}
    return {"horizons": result, "schedule_sha256": schedule_hash(indices), "split": "held-out worlds"}


class ControlledActor:
    """SM's reward/survival/terminal-bootstrap formulation with frozen WM/norms."""

    def __init__(self, wm, pi, task, controls, critic_on, seed, device):
        self.wm, self.pi, self.task, self.c = wm, pi, task, controls
        self.critic_on, self.device = critic_on, device
        set_requires_grad(wm, False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(300_000 + seed)
            self.critic = Critic(OBS_DIM + GOAL_FRAME_DIM * controls.goal_frames).to(device)
        self.critic.norm.load_state_dict(pi.norm.state_dict())
        self.opt_pi = torch.optim.AdamW(pi.parameters(), lr=controls.lr, weight_decay=controls.weight_decay)
        self.opt_v = torch.optim.AdamW(self.critic.parameters(), lr=controls.lr, weight_decay=controls.weight_decay)
        self.rollout = self._rollout

    def _rollout(self, s, frame, previous):
        c, task = self.c, self.task
        S, f, a_prev = unflatten_state(s), frame, previous
        alive, J = torch.ones(s.shape[0], device=s.device), torch.zeros(s.shape[0], device=s.device)
        X, rewards, dones = [task.critic_features(S, f, a_prev, c.goal_frames)], [], []
        for t in range(c.horizon):
            a = self.pi.from_features(X[-1])
            S = self.wm.step(S, task.setpoint(a, f))
            f = task.ref.next_frame(f)
            r, d = task.reward(S, f, a, a_prev), task.soft_termination(S, f)
            J = J + c.gamma**t * alive * r
            alive = alive * (1 - d)
            a_prev = a
            rewards.append(r), dones.append(d)
            X.append(task.critic_features(S, f, a_prev, c.goal_frames))
        if self.critic_on:
            J = J + c.gamma**c.horizon * alive * self.critic(X[-1])
        return -J.mean(), torch.stack(X).detach(), torch.stack(rewards).detach(), torch.stack(dones).detach(), alive.mean().detach()

    def update(self, starts, permutation_seed):
        c = self.c
        set_requires_grad(self.critic, False)
        loss, X, r, d, alive = self.rollout(*starts)
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.pi.parameters(), c.grad_clip)
        nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
        if not bool(torch.isfinite(grad)):
            raise FloatingPointError("non-finite actor gradient")
        self.opt_pi.step()
        value_loss = torch.zeros((), device=self.device)
        if self.critic_on:
            set_requires_grad(self.critic, True)
            with torch.no_grad():
                V, targets = self.critic(X), []
                R = V[-1]
                for t in range(c.horizon - 1, -1, -1):
                    R = r[t] + c.gamma * (1 - d[t]) * ((1 - c.lam) * V[t + 1] + c.lam * R)
                    targets.append(R)
                targets = torch.stack(targets[::-1]).reshape(-1)
            inputs = X[:-1].reshape(-1, X.shape[-1])
            # An isolated generator prevents critic training from moving actor-start RNG.
            generator = torch.Generator(device=self.device).manual_seed(permutation_seed)
            for _ in range(c.critic_epochs):
                perm = torch.randperm(inputs.shape[0], generator=generator, device=self.device)
                for idx in perm.tensor_split(c.critic_minibatches):
                    value_loss = (self.critic(inputs[idx]) - targets[idx]).square().mean()
                    self.opt_v.zero_grad(set_to_none=True)
                    value_loss.backward()
                    value_grad = nn.utils.clip_grad_norm_(self.critic.parameters(), c.grad_clip)
                    if not bool(torch.isfinite(value_grad)):
                        raise FloatingPointError("non-finite critic gradient")
                    self.opt_v.step()
        return loss.detach(), value_loss.detach(), r.mean(), grad.detach(), alive


@torch.no_grad()
def evaluate_policy(pi, task, model, device, seed, num_envs=64, artifact=None):
    """Full flight, common perturbed starts, no exploration/resets, real physics."""
    from ndm_gym.evaluate_quadrotor import rollout
    from ndm_gym.sim.rigid.quadrotor_sim import QuadSim
    from ndm_gym.robots.quadrotor import CONTROL_DT

    goals = (pi.norm.mean.numel() - OBS_DIM) // GOAL_FRAME_DIM

    class Actor:
        def act(self, S, a_prev, frame):
            return pi(task.obs(S, a_prev), task.goal(S, frame, goals))

    actor = Actor()
    torch.manual_seed(700_000 + seed)
    sim = QuadSim(model, task, num_envs, device)
    start = int(task.ref.start[0])
    # Re-seed after simulator construction so paired initial perturbations are identical.
    torch.manual_seed(800_000 + seed)
    states, failed, until = rollout(sim, actor, task, start)
    frames = torch.arange(start, start + states.shape[0], device=device).unsqueeze(-1)
    errors = task.errors(unflatten_state(states), frames)
    ok = ~failed
    if artifact is not None:
        np.savez_compressed(artifact, position_distance_m=errors["pos"].cpu().numpy(),
                            success=ok.cpu().numpy(), until_step=until.cpu().numpy(),
                            initial_states=states[0].cpu().numpy(), control_dt=CONTROL_DT,
                            seed=800_000 + seed, reference_start=start)
    # Failed flights are also represented by success and survival, never hidden by a conditional error mean.
    return {"success_rate": float(ok.float().mean()), "flown_s": float(until.float().mean() * CONTROL_DT),
            "pos_mm_success_only": float(errors["pos"][:, ok].mean() * 1000) if bool(ok.any()) else None,
            "pos_mm_all_rollouts": float(errors["pos"].mean() * 1000), "num_envs": num_envs,
            "initial_states_sha256": state_hash({"s0": states[0]}), "evaluation_seed": 800_000 + seed}


def collect(args):
    from ndm_gym.sim.rigid.quadrotor_sim import QuadSim

    target = Path(args.out)
    if target.exists():
        raise ValueError(f"refusing to overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.behavior_ckpt, map_location=args.device, weights_only=False)
    source = ck["args"]
    flights, data_dir = source["flight"], args.data_dir or source["data_dir"]
    controls = Controls(goal_frames=source["goal_frames"], goal_stride=source["goal_stride"])
    model, _, task = build(flights, data_dir, args.device, goal_stride=controls.goal_stride)
    behavior = init_policy(args.seed, controls, args.device)
    behavior.load_state_dict(ck["pi"])
    behavior.eval()
    torch.manual_seed(args.seed)
    sim = QuadSim(model, task, args.train_envs + args.test_envs, args.device, stagger=True)
    previous = torch.zeros(sim.N, 4, device=args.device)
    records = {k: [] for k in ("s", "s1", "u", "a_prev", "f", "done")}
    sync(args.device)
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(args.steps):
            s, f = sim.state().clone(), sim.f.clone()
            S = unflatten_state(s)
            a = behavior(task.obs(S, previous), task.goal(S, f, controls.goal_frames))
            a = (a + args.noise * torch.randn_like(a)).clamp(-1, 1)
            u = task.setpoint(a, f)
            s1, _, done = sim.step(u)
            row = {"s": s, "s1": s1, "u": u, "a_prev": previous.clone(), "f": f, "done": done}
            for key, value in row.items():
                records[key].append(value.cpu().clone())
            previous = torch.where(done[:, None], torch.zeros_like(a), a)
    sync(args.device)
    meta = {"schema": SCHEMA, "seed": args.seed, "flight": flights, "data_dir": str(Path(data_dir).resolve()),
            "goal_frames": controls.goal_frames, "goal_stride": controls.goal_stride, "steps": args.steps,
            "train_envs": args.train_envs, "test_envs": args.test_envs, "substeps": sim.substeps,
            "behavior_checkpoint_sha256": file_hash(args.behavior_ckpt), "behavior_checkpoint": str(Path(args.behavior_ckpt).resolve()),
            "behavior_training_sim_steps_excluding_warmup": ck.get("sim_steps", ck.get("iteration", 0) * source.get("num_envs", 0)),
            "behavior_training_warmup_steps": source.get("warmup_steps", 0) * source.get("num_envs", 0),
            "exploration_noise": args.noise, "collection_wall_s": time.perf_counter() - started,
            "runtime": runtime(args.device),
            "independent_training_transitions": args.steps * args.train_envs,
            "independent_holdout_transitions": args.steps * args.test_envs}
    data = {"meta": meta, "tensors": {k: torch.stack(v) for k, v in records.items()},
            "initial_pi": cpu_state(init_policy(args.seed, controls, "cpu"))}
    meta["transition_hashes"] = {k: state_hash({k: v}) for k, v in data["tensors"].items()}
    atomic_save(data, target)
    write_json(meta, target.with_suffix(".json"))
    print(json.dumps(meta), flush=True)


def train_wm(args):
    out = new_output(args.out)
    data, meta = load_dataset(args.dataset, args.device)
    controls = controls_from_args(args, meta)
    replay = DatasetReplay(data, args.samples)
    task = configured_task(meta, args.device)
    wm, pi, hashes = initialize(data, replay, task, controls, args.kind, args.device)
    indices = schedule(400_000 + meta["seed"], controls.wm_updates, controls.wm_batch, replay.steps, replay.worlds, controls.wm_window)
    hashes["wm_schedule"] = schedule_hash(indices)
    indices = tuple(x.to(args.device) for x in indices)
    opt = torch.optim.AdamW(wm.parameters(), lr=controls.lr, weight_decay=controls.weight_decay)
    loss_fn = lambda s, u, s1, mask: wm_loss(wm, s, u, s1, mask)
    if args.compile:
        loss_fn = torch.compile(loss_fn, mode=args.compile_mode)
    config = {"schema": SCHEMA, "stage": "wm", "kind": args.kind, "samples": args.samples,
              "dataset": str(Path(args.dataset).resolve()), "dataset_sha256": file_hash(args.dataset), "seed": meta["seed"],
              "controls": controls.asdict(), "compile": args.compile, "compile_mode": args.compile_mode, "hashes": hashes,
              "runtime": runtime(args.device), "normalizers": "frozen, fitted only on the permitted training prefix",
              "wm_requested_windows": controls.wm_updates * controls.wm_batch,
              "wm_requested_transition_slots": controls.wm_updates * controls.wm_batch * controls.wm_window}
    write_json(config, out / "config.json")
    sync(args.device)
    started = time.perf_counter()
    with open(out / "train_log.csv", "w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("update", "wall_s", "wm_loss"))
        for i in range(controls.wm_updates):
            w = replay.windows(indices[0][i], indices[1][i], controls.wm_window)
            loss = loss_fn(w["s"][:, 0], w["u"], w["s1"], w["mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(wm.parameters(), controls.grad_clip)
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError("non-finite WM gradient")
            opt.step()
            if (i + 1) % args.log_every == 0 or i + 1 == controls.wm_updates:
                sync(args.device)
                row = (i + 1, time.perf_counter() - started, float(loss.detach()))
                writer.writerow(row)
                stream.flush()
                print(f"wm kind={args.kind} seed={meta['seed']} samples={args.samples} update={row[0]} wall_s={row[1]:.2f} loss={row[2]:.6g}", flush=True)
    sync(args.device)
    training_wall = time.perf_counter() - started
    metrics = wm_metrics(wm, DatasetReplay(data, split="test"), meta["seed"], args.eval_batch)
    metrics.update(training_wall_s=training_wall, final_wm_sha256=state_hash(wm.state_dict()))
    write_json(metrics, out / "metrics.json")
    atomic_save({"config": config, "meta": meta, "wm": cpu_state(wm), "pi": cpu_state(pi), "opt_wm": opt.state_dict(),
                 "iteration": controls.wm_updates, "training_wall_s": training_wall, "metrics": metrics}, out / "last.pt")


def train_actor(args):
    out = new_output(args.out)
    ck = torch.load(args.wm_ckpt, map_location=args.device, weights_only=False)
    config, meta = ck["config"], ck["meta"]
    dataset = args.dataset or config["dataset"]
    if file_hash(dataset) != config["dataset_sha256"]:
        raise ValueError("dataset does not match the WM checkpoint")
    data, _ = load_dataset(dataset, args.device)
    controls = Controls(**{**config["controls"], "hidden": tuple(config["controls"]["hidden"])})
    if args.actor_updates is not None:
        controls = dataclasses.replace(controls, actor_updates=args.actor_updates)
    replay = DatasetReplay(data, config["samples"])
    model, _, task = build(meta["flight"], args.data_dir or meta["data_dir"], args.device, goal_stride=controls.goal_stride)
    wm = QuadWorldModel(hidden=controls.hidden, kind=config["kind"], substeps=meta["substeps"]).to(args.device)
    pi = init_policy(meta["seed"], controls, args.device)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck["pi"])
    actor = ControlledActor(wm, pi, task, controls, args.critic == "on", meta["seed"], args.device)
    if args.compile:
        actor.rollout = torch.compile(actor._rollout, mode=args.compile_mode)
    indices = schedule(500_000 + meta["seed"], controls.actor_updates, controls.actor_batch, replay.steps, replay.worlds)
    run_config = {**config, "stage": "actor", "critic": args.critic, "wm_checkpoint": str(Path(args.wm_ckpt).resolve()),
                  "wm_checkpoint_sha256": file_hash(args.wm_ckpt), "controls": controls.asdict(), "compile": args.compile,
                  "compile_mode": args.compile_mode, "hashes": {**config["hashes"], "actor_schedule": schedule_hash(indices),
                  "frozen_wm": state_hash(wm.state_dict()), "actor_initial": state_hash(pi.state_dict())}}
    run_config.update(runtime=runtime(args.device), actor_requested_starts=controls.actor_updates * controls.actor_batch,
                      actor_imagined_transition_slots=controls.actor_updates * controls.actor_batch * controls.horizon,
                      critic_optimizer_steps=(controls.actor_updates * controls.critic_epochs * controls.critic_minibatches
                                              if args.critic == "on" else 0),
                      intervention="terminal learned-V bootstrap and its fitting enabled versus zero bootstrap; common reward and H")
    write_json(run_config, out / "config.json")
    indices = tuple(x.to(args.device) for x in indices)
    sync(args.device)
    started = time.perf_counter()
    evaluations = []
    with open(out / "train_log.csv", "w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("update", "wall_s", "actor_loss", "critic_loss", "imag_reward", "grad_norm", "imag_survival"))
        evaluation_wall = 0.0
        for i in range(controls.actor_updates):
            values = actor.update(replay.starts(indices[0][i], indices[1][i]), 900_000 + 10000 * meta["seed"] + i)
            if (i + 1) % args.log_every == 0 or i + 1 == controls.actor_updates:
                sync(args.device)
                row = (i + 1, time.perf_counter() - started - evaluation_wall, *(float(v) for v in values))
                writer.writerow(row)
                stream.flush()
                print(f"actor kind={config['kind']} critic={args.critic} seed={meta['seed']} samples={config['samples']} update={row[0]} wall_s={row[1]:.2f} loss={row[2]:.6g}", flush=True)
            if args.eval_every and (i + 1) % args.eval_every == 0:
                sync(args.device)
                eval_started = time.perf_counter()
                evaluation = evaluate_policy(pi, task, model, args.device, meta["seed"], args.eval_envs,
                                             out / f"evaluation_{i+1:06d}.npz")
                sync(args.device)
                evaluation_wall += time.perf_counter() - eval_started
                evaluations.append({"update": i + 1, "policy": evaluation})
                write_json({"evaluations": evaluations}, out / "evaluations.json")
            if args.checkpoint_every and (i + 1) % args.checkpoint_every == 0:
                atomic_save({"pi": cpu_state(pi), "wm": cpu_state(wm), "config": run_config, "iteration": i + 1}, out / f"actor_{i+1:06d}.pt")
    sync(args.device)
    training_wall = time.perf_counter() - started - evaluation_wall
    eval_started = time.perf_counter()
    evaluation = None if args.skip_eval else evaluate_policy(pi, task, model, args.device, meta["seed"], args.eval_envs,
                                                           out / "evaluation.npz")
    sync(args.device)
    metrics = {"training_wall_s": training_wall, "periodic_evaluation_wall_s": evaluation_wall, "policy": evaluation,
               "final_evaluation_wall_s": time.perf_counter() - eval_started,
               "final_pi_sha256": state_hash(pi.state_dict()), "frozen_wm_sha256": state_hash(wm.state_dict()),
               "actor_updates": controls.actor_updates, "independent_training_samples": config["samples"],
               "behavior_pretraining_cost_excluded_from_sample_axis": True}
    write_json(metrics, out / "metrics.json")
    atomic_save({"config": run_config, "meta": meta, "wm": cpu_state(wm), "pi": cpu_state(pi), "critic": cpu_state(actor.critic),
                 "opt_pi": actor.opt_pi.state_dict(), "opt_v": actor.opt_v.state_dict(), "iteration": controls.actor_updates,
                 "training_wall_s": training_wall, "metrics": metrics}, out / "last.pt")


def controls_from_args(args, meta):
    values = {field.name: getattr(args, field.name) for field in dataclasses.fields(Controls) if hasattr(args, field.name)}
    values["hidden"] = tuple(values["hidden"])
    return Controls(**{**values, "goal_frames": meta["goal_frames"], "goal_stride": meta["goal_stride"]})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    q = commands.add_parser("collect")
    q.add_argument("--behavior-ckpt", "--checkpoint", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--data-dir")
    q.add_argument("--train-envs", type=int, default=1024)
    q.add_argument("--test-envs", type=int, default=256)
    q.add_argument("--steps", type=int, default=1024)
    q.add_argument("--noise", type=float, default=0.1)
    q.add_argument("--device", default="cuda:0")
    q.set_defaults(func=collect)
    q = commands.add_parser("wm")
    q.add_argument("--dataset", required=True)
    q.add_argument("--samples", required=True, type=int)
    q.add_argument("--kind", required=True, choices=("accel", "increment"))
    for field in dataclasses.fields(Controls):
        if field.name in ("goal_frames", "goal_stride"):
            continue
        options = {"default": field.default, "type": type(field.default)}
        if field.name == "hidden":
            options = {"default": field.default, "type": int, "nargs": "+"}
        q.add_argument("--" + field.name.replace("_", "-"), **options)
    q.add_argument("--eval-batch", type=int, default=512)
    q.set_defaults(func=train_wm)
    a = commands.add_parser("actor")
    a.add_argument("--wm-ckpt", required=True)
    a.add_argument("--critic", required=True, choices=("on", "off"))
    a.add_argument("--dataset")
    a.add_argument("--data-dir")
    a.add_argument("--actor-updates", type=int)
    a.add_argument("--eval-envs", type=int, default=64)
    a.add_argument("--eval-every", type=int, default=0)
    a.add_argument("--skip-eval", action="store_true")
    a.add_argument("--checkpoint-every", type=int, default=0)
    a.set_defaults(func=train_actor)
    for q in (q, a):
        q.add_argument("--out", required=True)
        q.add_argument("--device", default="cuda:0")
        q.add_argument("--compile", action="store_true")
        q.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune"), default="default")
        q.add_argument("--log-every", type=int, default=100)
    return p


def main():
    args = parser().parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.func(args)


if __name__ == "__main__":
    main()
