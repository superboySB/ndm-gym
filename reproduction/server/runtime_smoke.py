"""Exercise CUDA eager/compiled operations and the original MuJoCo-Warp QuadSim."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", default="outputs/causal-20261211/runtime/smoke-gpu4.json")
    args = cli.parse_args()
    import torch
    import warp as wp
    from ndm_gym.train_quadrotor import build
    from ndm_gym.sim.rigid.quadrotor_sim import QuadSim

    start = time.perf_counter()
    torch.manual_seed(0)
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    expected_uuid = os.environ.get("NDM_EXPECTED_GPU_UUID")
    if expected_uuid:
        assert gpu_uuid.removeprefix("GPU-").lower() == expected_uuid.removeprefix("GPU-").lower()
    a = torch.randn(64, 64, device="cuda")
    eager = a @ a
    compiled = torch.compile(lambda x: torch.sin(x @ x), fullgraph=True)(a)
    torch.cuda.synchronize()
    assert torch.allclose(compiled, eager.sin(), atol=3e-5, rtol=3e-5)
    model, spec, task = build(["flight-01a-ellipse"], "reproduction/data/drone_racing", "cuda:0")
    sim = QuadSim(model, task, 32, "cuda:0", episode=20)
    for _ in range(3):
        u = task.setpoint(torch.zeros(32, 4, device="cuda"), sim.f)
        state, term, done = sim.step(u)
        assert state.shape == (32, 13) and bool(torch.isfinite(state).all())
    torch.cuda.synchronize()
    from reproduction.verify_source import identity
    result = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "success": True,
              "python": platform.python_version(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
              "gpu_uuid": gpu_uuid, "expected_gpu_uuid": expected_uuid,
              "torch_arch_list": torch.cuda.get_arch_list(), "visible_devices": torch.cuda.device_count(),
              "packages": {p: importlib.metadata.version(p) for p in ("torch", "warp-lang", "mujoco", "mujoco-warp")},
              "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version",
                  "--format=csv,noheader"], text=True).strip(),
              "quad_sim_steps": 3, "quad_sim_envs": 32, "state_shape": list(state.shape),
              "seconds": time.perf_counter() - start, "source_identity": identity()}
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
