"""Collect status/logs from this experiment's labeled containers, read-only."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--request-base64", required=True)
    args = cli.parse_args()
    request = json.loads(base64.b64decode(args.request_base64, validate=True))
    root = Path(request["root"]).resolve(strict=True)
    if not root.is_relative_to(Path("/diff/dzp_is_sb")):
        raise ValueError("Expected the authorized source directory")
    target = root / "outputs/causal-20261211/runtime/containers"
    target.mkdir(parents=True, exist_ok=True)
    ids = subprocess.check_output(["docker", "ps", "--all", "--quiet", "--filter",
        "label=ndm-gym.owner=causal-20261211"], text=True).split()
    for identifier in ids:
        value = json.loads(subprocess.check_output(["docker", "inspect", identifier]))[0]
        name = value["Name"].lstrip("/")
        if not name.startswith("ndm-causal-") or value["Config"]["Labels"].get("ndm-gym.owner") != "causal-20261211":
            continue
        status = {"collected_utc": datetime.now(timezone.utc).isoformat(), "name": name,
                  "id": value["Id"], "image": value["Image"], "state": value["State"],
                  "runtime": value["HostConfig"]["Runtime"]}
        (target / f"{name}.json").write_text(json.dumps(status, indent=2) + "\n")
        output = subprocess.run(["docker", "logs", "--timestamps", identifier],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True).stdout
        (target / f"{name}.log").write_bytes(output)


if __name__ == "__main__":
    main()
