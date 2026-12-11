"""Shared, serializable controls for the fixed-data quadrotor interventions.

This is a separate experiment entry point; it does not alter the published
SuperTrack/SuperMimic implementations. In particular, the critic intervention
means SM's learned terminal bootstrap versus zero terminal bootstrap, under the
same discounted tracking reward and finite imagination horizon. Their finite-H
surrogate objectives differ by that term. It does not identify a pure variance
reduction effect at an identical finite-H numerical objective.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

SCHEMA = "quadrotor-fixed-data-causal-v1"
SEEDS = (0, 1, 2)
SAMPLE_BUDGETS = (131_072, 524_288, 1_048_576)


@dataclass(frozen=True)
class Controls:
    hidden: tuple[int, ...] = (256, 256, 256)
    wm_updates: int = 1000
    actor_updates: int = 1000
    wm_batch: int = 512
    actor_batch: int = 256
    wm_window: int = 8
    horizon: int = 32
    lr: float = 0.0004
    gamma: float = 0.99
    lam: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    goal_frames: int = 5
    goal_stride: int = 5

    def asdict(self):
        return asdict(self)


def tensor_hash(tensor: torch.Tensor) -> str:
    x = tensor.detach().contiguous().cpu()
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(str(tuple(x.shape)).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def state_hash(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode())
        value = state[key]
        h.update((tensor_hash(value) if isinstance(value, torch.Tensor) else json.dumps(value, sort_keys=True)).encode())
    return h.hexdigest()


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_state(module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def atomic_save(value: dict, path: str | Path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def write_json(value: dict, path: str | Path):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def schedule(seed: int, updates: int, batch: int, steps: int, worlds: int, window: int = 1):
    """Generate schedules on CPU before training, independent of model RNG use."""
    if steps < window or worlds < 1:
        raise ValueError("dataset prefix is smaller than the requested window")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    times = torch.randint(steps - window + 1, (updates, batch), generator=rng)
    envs = torch.randint(worlds, (updates, batch), generator=rng)
    return times, envs


def schedule_hash(indices) -> str:
    return state_hash({str(i): v for i, v in enumerate(indices)})


def load_dataset(path, device="cpu"):
    """Return (complete dataset dictionary, metadata).

    tensors contain s/s1/u/a_prev/f/done in [time, world, ...] layout.
    Worlds [0:train_envs] train; remaining worlds are held out. A real-data
    budget is a chronological prefix within the training worlds only.
    """
    data = torch.load(path, map_location=device, weights_only=False)
    if data["meta"]["schema"] != SCHEMA:
        raise ValueError("unrecognized causal dataset schema")
    return data, data["meta"]


class DatasetReplay:
    def __init__(self, data, samples: int | None = None, split: str = "train"):
        self.meta = data["meta"]
        count = self.meta["train_envs"]
        if split == "train":
            if samples is None:
                samples = count * self.meta["steps"]
            if samples % count or samples > count * self.meta["steps"]:
                raise ValueError("sample budget must be a whole number of training-world rows within the stored data")
            self.tensors = {k: v[: samples // count, :count] for k, v in data["tensors"].items()}
        elif split == "test":
            self.tensors = {k: v[:, count:] for k, v in data["tensors"].items()}
        else:
            raise ValueError("split must be train or test")
        self.steps, self.worlds = self.tensors["s"].shape[:2]

    def windows(self, time_idx, env_idx, window):
        times = time_idx[:, None] + torch.arange(window, device=time_idx.device)[None]
        w = {k: v[times, env_idx[:, None]] for k, v in self.tensors.items()}
        # A terminating step is valid; all steps after it in the same window are not.
        w["mask"] = torch.cat((torch.ones_like(w["done"][:, :1]), ~w["done"][:, :-1]), 1).cumprod(1).float()
        return w

    def starts(self, time_idx, env_idx):
        return tuple(self.tensors[k][time_idx, env_idx] for k in ("s", "f", "a_prev"))
