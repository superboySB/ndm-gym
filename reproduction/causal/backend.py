"""Controlled quadrotor backend experiments; no GPU work happens on import.

``fixed`` measures collection plus *identical updates on a fixed physical replay*.
The collected transitions are deliberately discarded by the learner. This isolates
the cost of substituting the collection backend, rather than learning quality.

``online`` writes the selected backend's transitions into the learner's replay.
Both arms have the same initial actor, WM, optimizer, schedule and update budget;
the resulting data distribution and model bias are consequences of the backend.
The frozen simulator WM is independent of the WM being fitted during training.
Policies are always evaluated in MuJoCo-Warp, and per-world physical errors are
saved to permit independent reconstruction of the reported metrics.

Example (run paired arms sequentially on an otherwise idle GPU)::

  python -m reproduction.causal.backend --mode online --backend physics \
    --ckpt trained-wm.pt --dataset fixed-data.pt --out outputs/backend/physics-0
  python -m reproduction.causal.backend --mode online --backend learned \
    --ckpt trained-wm.pt --dataset fixed-data.pt --out outputs/backend/learned-0

Run seeds 0, 1, 2. A forward-only ratio is saved separately and never described
as end-to-end training speed. ``--wm-preparation-seconds`` must describe an
actually measured WM/data preparation cost; an unknown cost stays unknown.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=("fixed", "online"), required=True)
    p.add_argument("--backend", choices=("physics", "learned"), required=True)
    p.add_argument("--ckpt", type=Path, required=True, help="trained WM; its actor and optimizer are not reused by default")
    p.add_argument("--dataset", type=Path, help="physical dataset with meta/tensors, and optional initial_pi")
    p.add_argument("--dataset-samples", type=int, help="training-split prefix; default is the fitted WM budget or all training worlds")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", default="reproduction/data/drone_racing")
    p.add_argument("--flight", nargs="+", default=["flight-01a-ellipse"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--pi-batch", type=int, default=1024)
    p.add_argument("--wm-batch", type=int, default=1024)
    p.add_argument("--wm-batches", type=int, default=4)
    p.add_argument("--wm-window", type=int, default=8)
    p.add_argument("--buffer-steps", type=int, default=256)
    p.add_argument("--warmup-steps", type=int, default=32)
    p.add_argument("--wm-only-iters", type=int, default=0, help="both arms start from the same already fitted WM")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--lr-decay-iters", type=int, default=6000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500, help="physical evaluations, excluded from training clocks; 0: final only")
    p.add_argument("--eval-envs", type=int, default=256)
    p.add_argument("--initial-policy", choices=("random", "checkpoint"), default="random")
    p.add_argument("--learned-implementation", choices=("plain", "fused"), default="fused")
    p.add_argument("--no-graphs", action="store_true", help="development/debugging only, applied to both arms")
    p.add_argument("--no-compile", action="store_true", help="development/debugging only, applied to both arms")
    p.add_argument("--forward-steps", type=int, default=500)
    p.add_argument("--forward-warmup", type=int, default=50)
    p.add_argument("--forward-repeats", type=int, default=5)
    p.add_argument("--skip-forward", action="store_true")
    p.add_argument("--wm-preparation-seconds", type=float, help="measured data collection + WM fitting cost, not inferred from inference")
    p.add_argument("--wm-preparation-source", default=None, help="file/field describing the measured preparation cost")
    p.add_argument("--dry-run", action="store_true")
    return p


def validate(args) -> None:
    if args.mode == "fixed" and args.dataset is None:
        raise ValueError("fixed mode requires --dataset: the learner never trains on the measured collection")
    for key in ("iterations", "num_envs", "horizon", "pi_batch", "wm_batch", "wm_batches", "wm_window", "buffer_steps",
                "warmup_steps", "log_every", "eval_envs", "forward_steps", "forward_repeats"):
        if getattr(args, key) < 1:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if args.warmup_steps < args.wm_window or args.buffer_steps < args.wm_window:
        raise ValueError("warmup and replay must contain a full WM window")
    if args.wm_only_iters < 0 or args.wm_only_iters >= args.iterations:
        raise ValueError("--wm-only-iters must be in [0, iterations)")
    if args.eval_every < 0 or args.forward_warmup < 0:
        raise ValueError("evaluation interval and forward warmup cannot be negative")
    if args.wm_preparation_seconds is not None:
        if not math.isfinite(args.wm_preparation_seconds) or args.wm_preparation_seconds < 0:
            raise ValueError("WM preparation cost must be finite and nonnegative")
        if not args.wm_preparation_source:
            raise ValueError("--wm-preparation-seconds requires --wm-preparation-source")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(tree: Any) -> str:
    """Hash names, shapes, dtypes and raw values, independent of torch.save IDs."""
    import torch

    h = hashlib.sha256()

    def walk(value):
        if torch.is_tensor(value):
            t = value.detach().cpu().contiguous()
            h.update(str((str(t.dtype), tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                h.update(str(key).encode() + b"\0")
                walk(value[key])
        elif isinstance(value, (list, tuple)):
            h.update(str(type(value).__name__).encode())
            for item in value:
                walk(item)
        else:
            h.update(json.dumps(value, sort_keys=True, default=str).encode())

    walk(tree)
    return h.hexdigest()


def clean_json(value):
    """Emit standards-compliant JSON; failed-policy conditional errors are null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean_json(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def preparation_accounting(preparation_seconds: float | None, training_seconds: float, backend: str) -> dict:
    """Charge the measured common initialization to both controlled arms.

    Both arms deliberately start with the same fitted differentiable WM. The
    learned arm also freezes a copy as its simulator. Online WM update costs
    remain inside training_seconds; only the common pre-run preparation is
    amortized. A historical cost on different hardware must not be supplied.
    """
    prep = preparation_seconds
    return {
        "training_seconds": training_seconds,
        "shared_initial_wm_preparation_seconds": prep,
        "preparation_assignment": "same measured initialization charged to both arms; online WM fitting included in training",
        "training_plus_preparation_seconds": None if prep is None else training_seconds + prep,
        "amortized_training_plus_preparation_seconds": {
            str(n): None if prep is None else training_seconds + prep / n for n in (1, 3, 10, 100)
        },
    }


def load_dataset(path: Path, device):
    import torch

    obj = torch.load(path, map_location=device, weights_only=False)
    data = obj.get("tensors", obj.get("data"))
    if not isinstance(data, dict):
        raise ValueError("dataset must contain a tensors mapping")
    required = ("s", "s1", "u", "a_prev", "f", "done")
    if any(key not in data for key in required):
        raise ValueError("dataset must contain s/s1/u/a_prev/f/done")
    shape = data["s"].shape[:2]
    if len(data["s"].shape) != 3 or data["s"].shape[-1] != 13:
        raise ValueError("dataset state shape must be [time, world, 13]")
    if any(data[key].shape[:2] != shape for key in required):
        raise ValueError("dataset fields must share [time, world]")
    return obj, {key: data[key] for key in required}


def select_training_data(obj: dict, data: dict, samples: int | None = None) -> dict:
    """Keep held-out worlds out of the fixed update replay and input statistics."""
    meta = obj.get("meta", {})
    T, N = data["s"].shape[:2]
    worlds = meta.get("train_envs", N)
    if not 1 <= worlds <= N:
        raise ValueError("invalid training world split")
    if samples is None:
        samples = worlds * T
    if samples < worlds or samples % worlds or samples > worlds * T:
        raise ValueError("dataset samples must be whole training-world rows within the stored data")
    return {key: value[:samples // worlds, :worlds] for key, value in data.items()}


def fill_replay(data: dict, capacity: int, device):
    from ndm_gym.algos.quadrotor_algos import WINDOW_KEYS, replay_fields
    from ndm_gym.buffer import ReplayBuffer

    T, N = data["s"].shape[:2]
    buffer = ReplayBuffer(max(capacity, T), N, device, fields=replay_fields(), priorities=False)
    buffer.window_keys = WINDOW_KEYS
    for t in range(T):
        buffer.add({key: value[t] for key, value in data.items()})
    return buffer


def optimizer_step_counts(opt) -> list[int]:
    """Read executed Adam steps, including finite_step's skipped-update behavior."""
    import torch

    adam = getattr(opt, "adam", opt)
    return sorted({int(value["step"].item() if torch.is_tensor(value["step"]) else value["step"])
                   for value in adam.state.values() if "step" in value})


def training_args(args, checkpoint):
    """One explicit ST objective/configuration shared by the two backend arms."""
    from ndm_gym.train_quadrotor import parse_args

    src = checkpoint.get("args", {})
    meta = checkpoint.get("meta", {})
    for key, expected in (("goal_frames", 5), ("goal_stride", 5), ("substeps", 4)):
        actual = src.get(key, meta.get(key, expected))
        if actual != expected:
            raise ValueError(f"backend controls require {key}={expected}, checkpoint has {actual}")
    controls = checkpoint.get("config", {}).get("controls", {})
    hidden = src.get("wm_hidden", controls.get("hidden", meta.get("hidden", [256, 256, 256])))
    act = src.get("wm_act", meta.get("act", "silu"))
    argv = ["--config", "quadrotor-supertrack-fast", "--flight", *args.flight,
            "--data_dir", args.data_dir, "--num_envs", str(args.num_envs), "--iterations", str(args.iterations),
            "--horizon", str(args.horizon), "--pi_batch", str(args.pi_batch), "--wm_batch", str(args.wm_batch),
            "--wm_batches", str(args.wm_batches), "--wm_window", str(args.wm_window),
            "--buffer_steps", str(args.buffer_steps), "--warmup_steps", str(args.warmup_steps),
            "--wm_only_iters", str(args.wm_only_iters), "--lr", str(args.lr), "--lr_decay_iters", str(args.lr_decay_iters),
            "--wm_hidden", *map(str, hidden), "--wm_act", act, "--seed", str(args.seed), "--log_dir", str(args.out)]
    if src.get("wm_no_ln", meta.get("no_ln", False)):
        argv.append("--wm_no_ln")
    targs = parse_args(argv)
    # The learned backend is a frozen inference copy; neither arm uses policy EMA.
    targs.pi_ema = 0.0
    targs.pi_lr_mult, targs.lr_decay_ret, targs.lr_decay_by = 1.0, 0.0, 0
    if args.no_graphs:
        targs.collect_graph = targs.update_graphs = False
    return targs


class LearnedSim:
    """Frozen learned dynamics with QuadSim's reset and termination contract.

    Initial states and reset draws come from the physical fixture's *same* reset
    function. The matrix state stays in fixed storage for collection CUDA graphs.
    The frozen parameters are never fitted to the transitions they generate.
    """

    def __init__(self, physical, wm, implementation: str):
        import torch
        from ndm_gym.tasks.quadrotor_tracking import unflatten_state

        self.fixture = physical
        self.task, self.ref, self.N, self.device = physical.task, physical.ref, physical.N, physical.device
        self.episode, self.substeps = physical.episode, physical.substeps
        self.f, self.last = physical.f.clone(), physical.last.clone()
        self.S = tuple(t.contiguous().clone() for t in unflatten_state(physical.state()))
        self.out = tuple(torch.empty_like(t) for t in self.S)
        self.u = torch.zeros(self.N, 4, device=self.device)
        self.wm = copy.deepcopy(wm).requires_grad_(False).eval()
        self.impl, self.net, self.copy_check = implementation, None, None
        if implementation == "fused":
            from ndm_gym.kernels.mlp_fused import FusedMLP, check
            from ndm_gym.worldmodels.quad_infer import inference_copy

            self.wm = inference_copy(self.wm, dtype=None, fused=True)
            self.net = FusedMLP(self.wm.wm.net, "tf32")
            with torch.no_grad():
                u = self.task.setpoint(torch.zeros_like(self.u), self.f)
                self.copy_check = check(self.wm.wm.net, self.net, self.wm.features(self.S, u))

    def torch_stream(self):
        return self.fixture.torch_stream()

    def state(self):
        from ndm_gym.tasks.quadrotor_tracking import flatten_state

        return flatten_state(self.S)

    def physics(self):
        if self.impl == "fused":
            self.wm.step_into(self.S, self.u, self.out, self.net)
            for dst, src in zip(self.S, self.out, strict=True):
                dst.copy_(src)
        else:
            nxt = self.wm.step(self.S, self.u)
            for dst, src in zip(self.S, nxt, strict=True):
                dst.copy_(src)

    def reset_masked(self, mask):
        import torch
        from ndm_gym.tasks.quadrotor_tracking import unflatten_state

        f, qpos, qvel, last = self.fixture._starts(self.N)
        reset = unflatten_state(torch.cat((qpos, qvel), -1))
        for dst, src in zip(self.S, reset, strict=True):
            m = mask.reshape((self.N,) + (1,) * (dst.ndim - 1))
            dst.copy_(torch.where(m, src, dst))
        self.f.copy_(torch.where(mask, f, self.f))
        self.last.copy_(torch.where(mask, last, self.last))

    def step_nosync(self, u, physics=None):
        import torch
        from ndm_gym.tasks.quadrotor_tracking import unflatten_state

        s = self.state()
        self.u.copy_(u)
        (self.physics if physics is None else physics)()
        self.f.copy_(self.ref.next_frame(self.f))
        s1 = self.state()
        bad = ~torch.isfinite(s1).all(-1)
        s1 = torch.where(bad.unsqueeze(-1), s, s1)
        term = bad | self.task.termination(unflatten_state(s1), self.f)
        done = term | (self.f >= self.last)
        self.reset_masked(done)
        return s1, term, done


class IsolatedRandomCall:
    """Keep collection Philox offsets out of fixed-replay learning schedules.

    CUDA graph implementations can reserve different numbers of random values.
    The collection stream is retained between calls, while the learner's CPU and
    CUDA RNG states are restored after each synchronized collection. This extra
    instrumentation is applied to both arms of the fixed-replay timing study.
    """

    def __init__(self, fn, seed: int, device: int | None = 0):
        import torch

        self.fn, self.device = fn, device
        self.devices = [] if device is None else [device]
        with torch.random.fork_rng(devices=self.devices):
            torch.manual_seed(seed)
            self.cpu_state = torch.get_rng_state()
            self.cuda_state = torch.cuda.get_rng_state(device) if device is not None else None

    def __call__(self):
        import torch

        with torch.random.fork_rng(devices=self.devices):
            torch.set_rng_state(self.cpu_state)
            if self.device is not None:
                torch.cuda.set_rng_state(self.cuda_state, self.device)
            result = self.fn()
            if self.device is not None:
                torch.cuda.synchronize(self.device)
            self.cpu_state = torch.get_rng_state()
            if self.device is not None:
                self.cuda_state = torch.cuda.get_rng_state(self.device)
        return result


def evaluation_metrics(errors, failed, until, dt: float, settle: int = 100) -> dict:
    """Match the official successful-flight conditional errors; also expose all worlds."""
    import torch

    ok = ~failed
    out = {"worlds": int(failed.numel()), "successes": int(ok.sum()), "success_rate": float(ok.float().mean()),
           "flown_s": float(until.float().mean() * dt)}
    for name, value in errors.items():
        scale = 1000.0 if name == "pos" else 180 / math.pi if name == "rot" else 1.0
        key = {"pos": "pos_mm", "rot": "rot_deg", "vel": "vel_m_s", "ang": "ang_rad_s"}[name]
        out[key] = scale * float(value[:, ok].mean()) if bool(ok.any()) else None
        # Unconditional distances include frames after failure and are labeled as such.
        out["all_worlds_" + key] = scale * float(value.mean())
    settled = errors["pos"][settle:, ok]
    out["pos_max_mm"] = 1000 * float(settled.max()) if settled.numel() else None
    return out


def evaluate_physical(model, task, algo, N: int, seed: int, directory: Path) -> dict:
    import numpy as np
    import torch
    from ndm_gym.evaluate_quadrotor import rollout
    from ndm_gym.robots.quadrotor import CONTROL_DT
    from ndm_gym.sim.rigid.quadrotor_sim import QuadSim
    from ndm_gym.tasks.quadrotor_tracking import unflatten_state

    directory.mkdir(parents=True, exist_ok=False)
    # Evaluation has its own RNG scope; checkpoint frequency never changes training.
    devices = [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(seed)
        sim = QuadSim(model, task, N, "cuda:0")
        results = {}
        for start in torch.unique(task.ref.start).tolist():
            states, failed, until = rollout(sim, algo, task, start)
            frames = torch.arange(start, start + states.shape[0], device=states.device).unsqueeze(-1)
            raw = task.errors(unflatten_state(states), frames)
            errors = {"pos": raw["pos"], "rot": raw["rot_sq"].sqrt(), "vel": raw["vel"], "ang": raw["ang"]}
            path = directory / f"flight_start_{start}.npz"
            np.savez_compressed(path, state=states.cpu().numpy(), failed=failed.cpu().numpy(), until=until.cpu().numpy(),
                                reference_p=task.ref.p[frames[:, 0]].cpu().numpy(),
                                reference_R=task.ref.R[frames[:, 0]].cpu().numpy(),
                                reference_v=task.ref.v[frames[:, 0]].cpu().numpy(),
                                reference_w=task.ref.w[frames[:, 0]].cpu().numpy(),
                                **{name + "_error": value.cpu().numpy() for name, value in errors.items()}, control_dt=CONTROL_DT,
                                termination_position_m=task.cfg.term_pos)
            compact = directory / f"flight_start_{start}_compact.npz"
            np.savez_compressed(compact, position_distance_m=errors["pos"].cpu().numpy(),
                                success=(~failed).cpu().numpy(), until_step=until.cpu().numpy(),
                                initial_states=states[0].cpu().numpy(), control_dt=CONTROL_DT,
                                seed=seed, reference_start=start, termination_position_m=task.cfg.term_pos)
            results[str(start)] = {**evaluation_metrics(errors, failed, until, CONTROL_DT),
                                   "trajectory_path": str(path), "trajectory_sha256": file_sha256(path),
                                   "compact_trajectory_path": str(compact), "compact_trajectory_sha256": file_sha256(compact),
                                   "initial_state_sha256": tree_sha256(states[0])}
    write_json(directory / "metrics.json", results)
    return results


def forward_benchmark(physical, learned, args) -> dict:
    """Fixed input, held command, forward control steps; no actor or training."""
    import statistics
    import torch
    import warp as wp

    initial = physical.state().clone()
    S0 = tuple(t.clone() for t in learned.S)
    command = physical.task.setpoint(torch.zeros_like(learned.u), physical.f).clone()
    stream = physical.torch_stream()

    def physics():
        physical.qpos.copy_(initial[:, :7])
        physical.qvel.copy_(initial[:, 7:])
        physical.ctrl.copy_(command)
        physical.physics()

    def neural():
        for dst, src in zip(learned.S, S0, strict=True):
            dst.copy_(src)
        learned.u.copy_(command)
        learned.physics()

    result = {"semantics": "fixed-state command-to-next-state only; CUDA graphs; input reset copies included",
              "num_envs": physical.N, "steps_per_repeat": args.forward_steps, "repeats": args.forward_repeats, "paths": {}}
    with torch.no_grad():
        for name, fn in (("physics", physics), ("learned", neural)):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            # Warp must join torch's outer capture for the physical kernels.
            warp_stream = wp.get_stream(physical.device)
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                wp.capture_begin(stream=warp_stream, external=True, capture_mode=wp.CaptureMode.THREAD_LOCAL)
                try:
                    fn()
                finally:
                    record = wp.capture_end(stream=warp_stream)
            seconds = []
            for _ in range(args.forward_repeats):
                for _ in range(args.forward_warmup):
                    graph.replay()
                torch.cuda.synchronize()
                began = time.perf_counter()
                for _ in range(args.forward_steps):
                    graph.replay()
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - began)
            result["paths"][name] = {"seconds": seconds,
                "median_world_steps_per_second": physical.N * args.forward_steps / statistics.median(seconds)}
            del record, graph
    result["forward_only_speedup"] = (result["paths"]["learned"]["median_world_steps_per_second"] /
                                         result["paths"]["physics"]["median_world_steps_per_second"])
    return result


def gpu_snapshot() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv"],
                                       text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as error:
        return str(error)


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    validate(args)
    if args.dry_run:
        print(json.dumps(clean_json({"no_experiment_run": True, "arguments": vars(args)}), indent=2))
        return
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    if not args.ckpt.is_file() or (args.dataset is not None and not args.dataset.is_file()):
        raise FileNotFoundError("checkpoint/dataset must exist before the experiment starts")
    args.out.mkdir(parents=True)
    started = time.perf_counter()
    write_json(args.out / "protocol.json", {"schema": "ndm.causal.backend.v1", "arguments": vars(args),
                "mode_semantics": "fixed replay updates, discarded collection" if args.mode == "fixed" else "backend transitions train the learner",
                "actor_objective": "official SuperTrack task-weighted tracking loss; identical across backend arms",
                "frozen_simulator_wm": True, "training_wm_is_separate": True,
                "fixed_collection_rng_isolated": args.mode == "fixed",
                "ckpt_sha256": file_sha256(args.ckpt), "dataset_sha256": file_sha256(args.dataset) if args.dataset else None,
                "source_sha256": {str(path): file_sha256(path) for path in (
                    Path(__file__), Path("ndm_gym/algos/quadrotor_algos.py"), Path("ndm_gym/algos/hand_fast.py"),
                    Path("ndm_gym/sim/rigid/quadrotor_sim.py"), Path("ndm_gym/worldmodels/quadrotor.py"))},
                "gpu_processes_before": gpu_snapshot(), "argv": sys.argv, "python": platform.python_version()})

    import numpy as np
    import torch
    import ndm_gym.core.nets as nets
    from ndm_gym.algos.common import lr_at, set_lr
    from ndm_gym.algos.hand_fast import update_functions
    from ndm_gym.algos.quadrotor_algos import QuadCollector, QuadSuperTrack, WINDOW_KEYS, replay_fields
    from ndm_gym.buffer import ReplayBuffer
    from ndm_gym.core.normalizer import RunningNorm
    from ndm_gym.sim.rigid.quadrotor_sim import QuadSim
    from ndm_gym.tasks.quadrotor_tracking import unflatten_state
    from ndm_gym.train_quadrotor import build

    if not torch.cuda.is_available():
        raise RuntimeError("backend experiments require a CUDA device")
    if args.no_compile:
        torch.compile = lambda fn, *a, **kw: fn
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    nets.AMP_DTYPE = None
    dev = "cuda:0"
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    fallback_kind = "increment" if ck.get("args", {}).get("algo") == "supermimic" else "accel"
    kind = ck.get("config", {}).get("kind", ck.get("meta", {}).get("kind", fallback_kind))
    if kind != "accel":
        raise ValueError("backend controls use an acceleration WM in both arms; supply an accel checkpoint")
    targs = training_args(args, ck)
    RunningNorm.no_sync = targs.no_sync
    # Initial actor/optimizer do not inherit any warmed-up training or WM RNG.
    torch.manual_seed(args.seed)
    model, _, task = build(args.flight, args.data_dir, dev, goal_stride=targs.goal_stride)
    algo = QuadSuperTrack(targs, task, dev)
    algo.wm.load_state_dict(ck["wm"])
    if args.initial_policy == "checkpoint":
        algo.pi.load_state_dict(ck["pi"])
    dataset_obj, data = load_dataset(args.dataset, dev) if args.dataset else ({}, None)
    if data is not None:
        samples = args.dataset_samples or ck.get("config", {}).get("samples")
        data = select_training_data(dataset_obj, data, samples)
    if args.initial_policy == "random" and "pi" in ck:
        # Preserve each seed's random weights; only the fixed physical feature statistics are shared.
        norm = {k.removeprefix("norm."): v for k, v in ck["pi"].items() if k.startswith("norm.")}
        algo.pi.norm.load_state_dict(norm)
    elif args.initial_policy == "random" and data is not None:
        with torch.no_grad():
            for t in range(data["s"].shape[0]):
                S = unflatten_state(data["s"][t])
                x = torch.cat((task.obs(S, data["a_prev"][t]), task.goal(S, data["f"][t], targs.goal_frames)), -1)
                algo.pi.norm.update(x)

    initial_learner = {key: tree_sha256(value) for key, value in algo.state_dict().items()}
    # A common physical fixture gives the two arms identical initial states/reset law.
    torch.manual_seed(args.seed + 10000)
    physical = QuadSim(model, task, args.num_envs, dev, episode=targs.episode, stagger=True)
    initial_sim = {"state": physical.state().clone(), "f": physical.f.clone(), "last": physical.last.clone()}
    learned = LearnedSim(physical, algo.wm, args.learned_implementation)
    sim = physical if args.backend == "physics" else learned

    def new_replay():
        replay = ReplayBuffer(args.buffer_steps, args.num_envs, dev, fields=replay_fields(), priorities=False)
        replay.window_keys = WINDOW_KEYS
        if targs.collect_graph or targs.update_graphs:
            replay.use_device_ptr(device_size=True)
        return replay

    collection_buffer = new_replay()
    if args.mode == "fixed":
        buffer = fill_replay(data, args.buffer_steps, dev)
        if buffer.size < args.wm_window:
            raise ValueError("fixed dataset has fewer steps than --wm-window")
        if targs.update_graphs:
            buffer.use_device_ptr(device_size=True)
        collection_algo = QuadSuperTrack(targs, task, dev)
        collection_algo.pi.load_state_dict(algo.pi.state_dict())
        collection_algo.wm.load_state_dict(algo.wm.state_dict())
    else:
        buffer, collection_algo = collection_buffer, algo
    collect = QuadCollector(sim, task, collection_algo, collection_buffer, targs)
    wm_update, pi_update = update_functions(algo, buffer, targs)
    write_json(args.out / "initial.json", {"learner_component_sha256": initial_learner,
        "physical_initial_state_sha256": tree_sha256(initial_sim), "simulator_wm_sha256": tree_sha256(ck["wm"]),
        "optimizer_initialization": "fresh identical optimizer for both arms; no checkpoint optimizer is loaded",
        "training_args": vars(targs), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "unknown")),
        "fused_copy_check": learned.copy_check, "preparation_source": args.wm_preparation_source})

    eval_seconds = 0.0
    evaluation = {}
    before = time.perf_counter()
    evaluation["0"] = evaluate_physical(model, task, algo, args.eval_envs, args.seed + 20000, args.out / "evaluation_000000")
    eval_seconds += time.perf_counter() - before
    initial_eval_seconds = eval_seconds
    forward_seconds = 0.0
    if not args.skip_forward:
        before = time.perf_counter()
        forward = forward_benchmark(physical, learned, args)
        torch.cuda.synchronize()
        forward_seconds = time.perf_counter() - before
        write_json(args.out / "forward.json", forward)
        # Forward tests have their own transient states, restored before collection.
        physical.qpos.copy_(initial_sim["state"][:, :7])
        physical.qvel.copy_(initial_sim["state"][:, 7:])
        physical.f.copy_(initial_sim["f"])
        physical.last.copy_(initial_sim["last"])
        for dst, src in zip(learned.S, unflatten_state(initial_sim["state"]), strict=True):
            dst.copy_(src)
        learned.f.copy_(initial_sim["f"])
        learned.last.copy_(initial_sim["last"])

    # All setup/checks/evaluation leave exactly the same training random stream.
    torch.manual_seed(args.seed + 30000)
    training_rng_initial_sha256 = tree_sha256({"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()})
    collect_call = IsolatedRandomCall(collect, args.seed + 40000) if args.mode == "fixed" else collect
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - started - eval_seconds - forward_seconds
    warmup_began = time.perf_counter()
    for _ in range(args.warmup_steps):
        collect_call()
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_began
    totals = {"collect_seconds": 0.0, "wm_seconds": 0.0, "policy_seconds": 0.0, "host_seconds": 0.0}
    rows, evaluation_points = [], []
    update_count = 0
    iteration_began = time.perf_counter()
    train_elapsed = 0.0
    with open(args.out / "phases.csv", "w", newline="") as f:
        columns = ["iteration", "collect_seconds", "wm_seconds", "policy_seconds", "host_seconds", "iteration_seconds",
                   "wm_loss", "pi_loss", "imag_survival", "collected_transitions", "physical_training_transitions"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for it in range(1, args.iterations + 1):
            row = {"iteration": it}
            begin = time.perf_counter()
            lr = lr_at(it, args.lr, args.lr_decay_iters)
            for opt in algo.optimizers:
                set_lr(opt, lr)
            torch.cuda.synchronize()
            boundary = time.perf_counter()
            row["host_seconds"] = boundary - begin
            collect_call()
            torch.cuda.synchronize()
            after = time.perf_counter()
            row["collect_seconds"] = after - boundary
            boundary = after
            wm_loss = wm_update()
            torch.cuda.synchronize()
            after = time.perf_counter()
            row["wm_seconds"] = after - boundary
            boundary = after
            pi_values = None
            if it > args.wm_only_iters:
                pi_values = pi_update()
                update_count += 1
            torch.cuda.synchronize()
            after = time.perf_counter()
            row["policy_seconds"] = after - boundary
            row["iteration_seconds"] = after - begin
            train_elapsed += row["iteration_seconds"]
            for key in totals:
                totals[key] += row[key]
            row.update(wm_loss=float(wm_loss), pi_loss=float(pi_values[0]) if pi_values else None,
                       imag_survival=float(pi_values[-1]) if pi_values else None,
                       collected_transitions=(args.warmup_steps + it) * args.num_envs,
                       physical_training_transitions=(args.warmup_steps + it) * args.num_envs if args.backend == "physics" else 0)
            writer.writerow(row)
            rows.append(row)
            if it % args.log_every == 0 or it == args.iterations:
                f.flush()
                print(json.dumps(clean_json({"mode": args.mode, "backend": args.backend, "seed": args.seed, **row})), flush=True)
            if (args.eval_every and it % args.eval_every == 0) or it == args.iterations:
                before = time.perf_counter()
                training_at_point = before - started - eval_seconds - forward_seconds
                evaluation[str(it)] = evaluate_physical(model, task, algo, args.eval_envs, args.seed + 20000,
                                                       args.out / f"evaluation_{it:06d}")
                duration = time.perf_counter() - before
                eval_seconds += duration
                evaluation_points.append({"iteration": it, "training_seconds": training_at_point,
                                          "training_phases_plus_warmup_seconds": warmup_seconds + train_elapsed,
                                          "collected_transitions": row["collected_transitions"],
                                          "physical_training_transitions": row["physical_training_transitions"]})
                write_json(args.out / "evaluations.json", {"evaluations": evaluation, "points": evaluation_points})

    torch.cuda.synchronize()
    loop_external_seconds = time.perf_counter() - iteration_began
    final_hashes = {key: tree_sha256(value) for key, value in algo.state_dict().items()}
    observed_steps = {"pi": optimizer_step_counts(algo.opt_pi), "wm": optimizer_step_counts(algo.opt_wm)}
    actual_collected = int(collect.acc["steps"])
    expected_collected = (args.warmup_steps + args.iterations) * args.num_envs
    if actual_collected != expected_collected:
        raise RuntimeError(f"collection accounting mismatch: {actual_collected} vs {expected_collected}")
    save_began = time.perf_counter()
    checkpoint = {**algo.state_dict(), "args": vars(targs), "iteration": args.iterations,
                  "sim_steps": args.iterations * args.num_envs,
                  "wall_time": warmup_seconds + train_elapsed, "causal_backend": vars(args)}
    torch.save(checkpoint, args.out / "last.pt")
    save_seconds = time.perf_counter() - save_began
    steady_rows = rows[len(rows) // 2:]
    steady = {key: sum(row[key] for row in steady_rows) / len(steady_rows) for key in totals}
    loop_training_seconds = loop_external_seconds - (eval_seconds - initial_eval_seconds)
    external_training_seconds = time.perf_counter() - started - eval_seconds - forward_seconds
    train_seconds = external_training_seconds
    # Synchronized phase instrumentation is identical in both arms and included.
    metrics = {"schema": "ndm.causal.backend.v1", "mode": args.mode, "backend": args.backend, "seed": args.seed,
        "iterations": args.iterations, "actor_updates_requested": update_count,
        "wm_optimizer_steps_requested": args.iterations * args.wm_batches,
        "optimizer_executed_step_counts": observed_steps,
        "all_requested_updates_executed": observed_steps == {"pi": [update_count], "wm": [args.iterations * args.wm_batches]},
        "collector_observed_transitions": actual_collected,
        "collected_transitions": (args.warmup_steps + args.iterations) * args.num_envs,
        "physical_training_transitions": (args.warmup_steps + args.iterations) * args.num_envs if args.backend == "physics" else 0,
        "fixed_dataset_transitions": int(data["s"].shape[0] * data["s"].shape[1]) if data is not None else None,
        "timing": {"setup_seconds": setup_seconds, "collection_warmup_seconds": warmup_seconds,
                   "synchronized_training_loop_seconds": train_elapsed, "phases": totals,
                   "steady_second_half_mean_seconds_per_iteration": steady,
                   "forward_benchmark_seconds": forward_seconds, "independent_physical_evaluation_seconds": eval_seconds,
                   "loop_external_seconds_including_evaluation_logging": loop_external_seconds,
                   "loop_training_seconds_including_logging": loop_training_seconds,
                   "training_phases_plus_warmup_seconds": warmup_seconds + train_elapsed,
                   "checkpoint_write_seconds": save_seconds, "process_seconds_until_metrics": time.perf_counter() - started,
                   "external_training_semantics": "entrypoint after CLI validation/output mkdir, then torch import/build/graphs/compile/warmup/updates/logging/checkpoint; excludes separately measured physical evaluations and forward benchmark",
                   "instrumentation": "GPU synchronized at every phase boundary; same for both backends",
                   **preparation_accounting(args.wm_preparation_seconds, train_seconds, args.backend)},
        "initial_learner_component_sha256": initial_learner, "final_learner_component_sha256": final_hashes,
        "training_rng_initial_sha256": training_rng_initial_sha256,
        "training_rng_final_sha256": tree_sha256({"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}),
        "frozen_simulator_wm_final_sha256": tree_sha256((learned.wm.wm if learned.impl == "fused" else learned.wm).state_dict()),
        "initial_physical_state_sha256": tree_sha256(initial_sim), "final_checkpoint_sha256": file_sha256(args.out / "last.pt"),
        "final_evaluation": evaluation[str(args.iterations)], "evaluation_points": evaluation_points,
        "gpu_processes_after": gpu_snapshot(),
        "interpretation": "fixed mode attributes computation cost only; online mode additionally changes training data and model bias; forward speedup is not training speedup"}
    write_json(args.out / "metrics.json", metrics)
    print(json.dumps(clean_json(metrics), indent=2), flush=True)


if __name__ == "__main__":
    main()
