"""Record local source hashes without copying credentials or runtime artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def main():
    result = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard", "-z"])
    names = sorted(set(result.decode().split("\0")) - {""})
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
              for name in names if (ROOT / name).is_file() and not (ROOT / name).is_symlink()}
    print(json.dumps({"checkout_commit": subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "files_sha256": hashes}, indent=2))


if __name__ == "__main__":
    main()
