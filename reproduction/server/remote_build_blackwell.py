"""Build the Torch CUDA 12.8 variant without changing the host environment."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--request-base64", required=True)
    args = cli.parse_args()
    request = json.loads(base64.b64decode(args.request_base64, validate=True))
    root = Path(request["root"]).resolve(strict=True)
    if not root.is_relative_to(Path("/diff/dzp_is_sb")):
        raise ValueError("Expected the authorized source directory")
    runtime = root / "outputs/causal-20261211/runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    base = json.loads(subprocess.check_output(["docker", "image", "inspect", request["base"]]))[0]
    (runtime / "blackwell-base-image-inspect.json").write_text(json.dumps(base, indent=2) + "\n")
    wheel_name = "torch-2.11.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"
    wheel = root.parent / "images/wheels" / wheel_name
    wheel_hash = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if wheel_hash != "d252cf975fb18c94a85336323ad425f473df56dab35a44b00399bd70c7a3b997":
        raise ValueError("Torch wheel does not match the official index SHA256")
    context = root.parent / "images/blackwell-build"
    context.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "reproduction/server/Dockerfile.blackwell", context / "Dockerfile.blackwell")
    context_wheel = context / wheel_name
    if not context_wheel.exists():
        try:
            os.link(wheel, context_wheel)
        except OSError:
            shutil.copyfile(wheel, context_wheel)
    command = ["docker", "build", "--pull=false", "--network=default", "--tag", request["tag"],
               "--build-arg", f"BASE_IMAGE={request['base']}", "--file", "Dockerfile.blackwell", "."]
    print(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                      "base_image_id": base["Id"], "torch_wheel_sha256": wheel_hash, "command": command}), flush=True)
    subprocess.run(command, cwd=context, check=True)
    image = json.loads(subprocess.check_output(["docker", "image", "inspect", request["tag"]]))[0]
    (runtime / "blackwell-image-inspect.json").write_text(json.dumps(image, indent=2) + "\n")
    # The final extraction has no network, GPU, source mounts, or mutation of the host.
    for name in ("blackwell-packages-before.txt", "blackwell-packages-after.txt", "blackwell-install-report.json"):
        result = subprocess.check_output(["docker", "run", "--rm", "--runtime", "runc", "--network", "none",
            image["Id"], "cat", f"/opt/ndm-official/{name}"])
        (runtime / name).write_bytes(result)
    def versions(name):
        result = {}
        for line in (runtime / name).read_text().splitlines():
            package = line.split("==", 1)[0].split(" @ ", 1)[0].lower().replace("_", "-")
            result[package] = line
        return result
    before = versions("blackwell-packages-before.txt")
    after = versions("blackwell-packages-after.txt")
    changes = {name: {"before": before.get(name), "after": after.get(name)}
               for name in sorted(set(before) | set(after)) if before.get(name) != after.get(name)}
    unrelated = [name for name in changes if name != "torch" and name != "cuda-toolkit" and not name.startswith("nvidia-")]
    (runtime / "blackwell-package-changes.json").write_text(json.dumps(
        {"changes": changes, "changed_non_cuda_dependencies": unrelated}, indent=2) + "\n")
    print(json.dumps({"tag": request["tag"], "image_id": image["Id"]}), flush=True)


if __name__ == "__main__":
    main()
