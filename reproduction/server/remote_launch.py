"""Launch an owned, bounded Docker job using the assigned GPU's CDI UUID.

This standard-library file is passed to the remote Python interpreter over SSH
stdin. Commands stay argument arrays, including the command inside the container.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone

GPU_UUIDS = {"4": "GPU-a29a9b47-c97d-9d1e-ad93-6fae617319b2",
             "5": "GPU-f1bef1c2-acae-8ddb-9061-1f5ae00c906a"}
NVML = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.580.126.20"


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--gpu", choices=["4", "5", "cpu"], required=True)
    value.add_argument("--name", required=True)
    value.add_argument("--cpus", type=float, default=8)
    value.add_argument("--memory", default="24g")
    value.add_argument("--cache-key", help="Reuse a named compilation cache across sequential jobs")
    value.add_argument("--detach", action="store_true")
    value.add_argument("--env", action="append", default=[])
    value.add_argument("command", nargs=argparse.REMAINDER)
    return value


def launch(request):
    args = parser().parse_args(request["args"])
    if not re.fullmatch(r"ndm-causal-[a-zA-Z0-9_.-]+", args.name):
        raise ValueError("Container name must use the owned ndm-causal- prefix")
    if not 0 < args.cpus <= 32:
        raise ValueError("Expected CPU allowance in (0, 32]")
    if not re.fullmatch(r"[1-9][0-9]*[mg]", args.memory):
        raise ValueError("Expected a positive Docker memory bound, e.g. 24g")
    cache_key = args.cache_key or args.name
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", cache_key) or cache_key in (".", ".."):
        raise ValueError("Cache key must be a single ordinary directory name")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("A container command is required after --")
    root = Path(request["root"]).resolve(strict=True)
    if not root.is_relative_to(Path("/diff/dzp_is_sb")):
        raise ValueError("Source must be below the authorized /diff/dzp_is_sb directory")
    if not (root / "reproduction" / "entrypoint.sh").is_file():
        raise ValueError("Expected a self-contained NDM Gym source checkout")
    image = json.loads(subprocess.check_output(["docker", "image", "inspect", request["image"]]))[0]
    outputs = root / "outputs"
    runtime = outputs / "causal-20261211" / "runtime"
    launches = runtime / "launches"
    launches.mkdir(parents=True, exist_ok=True)
    record = launches / f"{args.name}.json"
    if record.exists():
        raise FileExistsError(f"Refusing to overwrite the launch record {record}")
    source_manifest = (root / "source-manifest.json").read_bytes()
    source_hash = hashlib.sha256(source_manifest).hexdigest()
    source_snapshots = runtime / "source-manifests"
    source_snapshots.mkdir(exist_ok=True)
    snapshot = source_snapshots / f"{source_hash}.json"
    if not snapshot.exists():
        snapshot.write_bytes(source_manifest)
    cache = outputs / ".cache" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    docker = ["docker", "run", "--runtime", "runc", "--name", args.name,
              "--label", "ndm-gym.owner=causal-20261211", "--network", "none",
              "--cpus", str(args.cpus), "--memory", args.memory, "--shm-size", "4g",
              "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", "/workspace/ndm-gym",
              "--mount", f"type=bind,src={root},dst=/workspace/ndm-gym,readonly",
              "--mount", f"type=bind,src={outputs},dst=/workspace/ndm-gym/outputs",
              "--env", "HOME=/tmp", "--env", "USER=ndm", "--env", "LOGNAME=ndm",
              "--env", "PYTHONHASHSEED=0", "--env", "OMP_NUM_THREADS=1",
              "--env", "MKL_NUM_THREADS=1", "--env", "OPENBLAS_NUM_THREADS=1",
              "--env", "TORCHINDUCTOR_COMPILE_THREADS=2",
              "--env", f"XDG_CACHE_HOME=/workspace/ndm-gym/outputs/.cache/{cache_key}",
              "--env", f"TORCHINDUCTOR_CACHE_DIR=/workspace/ndm-gym/outputs/.cache/{cache_key}/inductor",
              "--env", f"TRITON_CACHE_DIR=/workspace/ndm-gym/outputs/.cache/{cache_key}/triton",
              "--env", f"CUDA_CACHE_PATH=/workspace/ndm-gym/outputs/.cache/{cache_key}/cuda",
              "--env", f"WARP_CACHE_PATH=/workspace/ndm-gym/outputs/.cache/{cache_key}/warp"]
    cdi_path = Path("/var/run/cdi/nvidia.yaml")
    gpu_status = None
    if args.gpu != "cpu":
        uuid = GPU_UUIDS[args.gpu]
        if not cdi_path.is_file() or f"name: {uuid}" not in cdi_path.read_text():
            raise ValueError("Assigned GPU UUID is absent from the existing CDI spec")
        query_env = dict(os.environ, LD_PRELOAD=NVML)
        gpu_status = subprocess.check_output(["nvidia-smi", f"--id={uuid}",
            "--query-gpu=index,uuid,name,pci.bus_id,memory.used,utilization.gpu",
            "--format=csv,noheader"], text=True, env=query_env).strip()
        docker += ["--device", f"nvidia.com/gpu={uuid}", "--env", "NVIDIA_VISIBLE_DEVICES=void",
                   "--env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "--env", "CUDA_VISIBLE_DEVICES=0",
                   "--env", f"NDM_EXPECTED_GPU_UUID={uuid}"]
    for value in args.env:
        if not re.match(r"^[A-Za-z_][A-Za-z_0-9]*=", value):
            raise ValueError("Expected --env NAME=value")
        if value.split("=", 1)[0] == "NVIDIA_VISIBLE_DEVICES":
            raise ValueError("NVIDIA_VISIBLE_DEVICES is fixed for CDI GPU isolation")
        docker += ["--env", value]
    if args.detach:
        docker += ["--detach"]
    docker += [image["Id"], *command]
    manifest = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "hostname": platform.node(),
                "kernel": platform.release(), "source": str(root), "image_id": image["Id"],
                "source_manifest_sha256": source_hash, "source_manifest_snapshot": str(snapshot),
                "image_tags": image.get("RepoTags", []), "docker_argv": docker,
                "gpu_status_before_launch": gpu_status,
                "cdi_sha256": hashlib.sha256(cdi_path.read_bytes()).hexdigest() if cdi_path.exists() else None,
                "nvidia_kernel_version": Path("/proc/driver/nvidia/version").read_text()
                    if Path("/proc/driver/nvidia/version").exists() else None}
    record.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"launch_record": str(record), "docker_argv": docker}), flush=True)
    completed = subprocess.run(docker)
    manifest["docker_run_exit_code"] = completed.returncode
    record.write_text(json.dumps(manifest, indent=2) + "\n")
    return completed.returncode


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--request-base64", required=True)
    args = cli.parse_args()
    request = json.loads(base64.b64decode(args.request_base64, validate=True))
    sys.exit(launch(request))


if __name__ == "__main__":
    main()
