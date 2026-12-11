#!/usr/bin/env python3
"""Prepare one remote directory strictly within a caller-supplied data mount.

The shell wrappers send this self-contained standard-library program through
SSH stdin. Its only CLI argument is a base64 JSON request, so paths are never
interpolated into a remote shell command.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
from typing import Callable


def _mount_target(path: Path) -> Path:
    """Return the canonical containing mount reported by Linux findmnt."""
    result = subprocess.run(
        ["findmnt", "--json", "--target", str(path), "--output", "TARGET"],
        capture_output=True,
        text=True,
        check=True,
    )
    mounts = json.loads(result.stdout).get("filesystems", [])
    if len(mounts) != 1 or not isinstance(mounts[0].get("target"), str):
        raise ValueError("Expected one unambiguous mounted filesystem")
    return Path(mounts[0]["target"]).resolve(strict=True)


def prepare_directory(
    required_mount: str | Path,
    destination: str | Path,
    *,
    find_mount: Callable[[Path], Path] = _mount_target,
) -> dict[str, str]:
    """Validate, create and revalidate a directory on the required data mount.

    Args:
        required_mount: Existing, non-root filesystem mount supplied by the user.
        destination: Absolute directory strictly below that mount. Existing
            symlinks are resolved before any write; an escaping link is rejected.
        find_mount: Mount resolver; injectable for offline filesystem tests.

    Returns:
        Canonical mount and destination strings for subsequent rsync operations.

    Raises:
        ValueError: A path is relative, contains a control character or parent
            traversal, escapes the mount, or crosses another mounted filesystem.
        OSError: A path is missing, is not a directory, changes while opened, or
            cannot be created. No directory is created before path/mount checks.

    Creation walks directory file descriptors with O_NOFOLLOW. Existing links
    have already been canonicalized; a replacement link cannot redirect mkdir.
    """
    for value in (required_mount, destination):
        text = os.fspath(value)
        if not Path(text).is_absolute() or ".." in Path(text).parts:
            raise ValueError("Remote paths must be absolute without '..'")
        if any(ord(character) < 32 or ord(character) == 127 for character in text):
            raise ValueError("Remote paths cannot contain control characters")
    mount = Path(required_mount).resolve(strict=True)
    target = Path(destination).resolve(strict=False)
    if mount == Path("/") or not mount.is_dir():
        raise ValueError("Required data mount must be an existing non-root directory")
    if target == mount or not target.is_relative_to(mount):
        raise ValueError("Remote destination must stay strictly below the required data mount")
    if Path(find_mount(mount)).resolve() != mount:
        raise ValueError("Required data directory is not a filesystem mount")

    anchor = target
    while not anchor.exists():
        anchor = anchor.parent
    if not anchor.is_dir():
        raise ValueError("Existing destination ancestor is not a directory")
    if Path(find_mount(anchor)).resolve() != mount:
        raise ValueError("Destination ancestor belongs to another filesystem mount")

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    descriptor = os.open(mount, flags)
    try:
        device = os.fstat(descriptor).st_dev
        current = mount
        for component in target.relative_to(mount).parts:
            if os.fstat(descriptor).st_dev != device or Path(find_mount(current)).resolve() != mount:
                raise ValueError("Destination crossed the required filesystem mount")
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                os.mkdir(component, mode=0o755, dir_fd=descriptor)
                child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
            current /= component
        if os.fstat(descriptor).st_dev != device:
            raise ValueError("Destination belongs to another filesystem")
        if target.resolve(strict=True) != target or Path(find_mount(target)).resolve() != mount:
            raise ValueError("Destination changed or left the required data mount")
    finally:
        os.close(descriptor)
    return {"mount": str(mount), "target": str(target)}


def main() -> None:
    """Decode the shell wrapper's request and print its canonical destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-base64", required=True)
    args = parser.parse_args()
    try:
        request = json.loads(base64.b64decode(args.request_base64, validate=True))
        if not isinstance(request, dict) or set(request) != {"mount", "target"}:
            raise ValueError("Expected exactly mount and target fields")
        if not all(isinstance(value, str) for value in request.values()):
            raise ValueError("Mount and target must be path strings")
        result = prepare_directory(request["mount"], request["target"])
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"Remote data directory refused: {error}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
