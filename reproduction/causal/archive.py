"""Archive completed causal experiments without large replays or full-state movies.

  python -m reproduction.causal.archive create --root outputs/causal-20261211 --dry-run
  python -m reproduction.causal.archive create --root outputs/causal-20261211
  python -m reproduction.causal.archive verify
  python -m reproduction.causal.archive unpack --dest reproduction/evidence/causal-20261211

Each part is smaller than 80 MiB. Unpacking preserves paths relative to --root,
so either analysis entry point can use --root <dest>. All original files stay
in outputs; the complete non-cache inventory includes excluded files' hashes.
No checkpoint is unpickled and no training or evaluation is launched here.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import time

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO / "outputs/causal-20261211"
DEFAULT_ARTIFACTS = REPO / "reproduction/artifacts/causal-20261211"
SCHEMA = "quadrotor-causal-archives-v1"
MAX_PART = 80 * 1024**2
CACHE_NAMES = {".cache", "cache", "__pycache__", ".pytest_cache", ".ruff_cache", ".git"}
TEXT_EXTENSIONS = {".json", ".jsonl", ".csv", ".log", ".txt", ".md", ".stdout", ".sha256"}
SECRET_NAMES = re.compile(r"(^|[_.-])(credentials?|secrets?|id_rsa|id_ed25519|private[-_]?key)([_.-]|$)", re.I)
SECRET_KEYS = re.compile(r"^(authorization|access_token|refresh_token|api_key|password|private_key|client_secret|secret)$", re.I)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def safe_name(name):
    require(isinstance(name, str) and name and "\\" not in name and "\x00" not in name, "Unsafe archive path")
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts and path.as_posix() == name and name != ".",
            f"Unsafe archive path: {name!r}")
    return path


def no_symlink_parents(path):
    path = Path(path).absolute()
    for component in (path, *path.parents):
        require(not component.is_symlink(), f"Symlink is not allowed: {component}")
    return path


def formal_completion(root):
    """Creation requires the complete requested matrix; smoke failures remain evidence."""
    missing = []

    def check(directory, files):
        missing.extend(str((directory / name).relative_to(root)) for name in files if not (directory / name).is_file())

    preparation = root / "preparation"
    check(preparation, ("preparation.json", "training/last.pt", "training/args.json", "training.stdout.log"))
    if (preparation / "preparation.json").is_file() and read(preparation / "preparation.json").get("status") != "complete":
        missing.append("preparation/preparation.json: status must be complete")
    for seed in (0, 1, 2):
        check(root / "fixed/data", (f"seed{seed}.pt", f"seed{seed}.json"))
        for samples in (131072, 524288, 1048576):
            for kind in ("accel", "increment"):
                check(root / f"fixed/wm/s{seed}/n{samples}/{kind}", ("config.json", "metrics.json", "train_log.csv", "last.pt"))
                for critic in ("off", "on"):
                    directory = root / f"fixed/actor/s{seed}/n{samples}/{kind}/{critic}"
                    check(directory, ("config.json", "metrics.json", "train_log.csv", "last.pt", "evaluation.npz"))
                    if (directory / "metrics.json").is_file() and read(directory / "metrics.json").get("policy") is None:
                        missing.append(str(directory.relative_to(root)) + ": final physical evaluation missing")
        for mode in ("fixed", "online"):
            for arm in ("physics", "learned"):
                directory = root / f"backend/{mode}/seed{seed}/{arm}"
                check(directory, ("protocol.json", "initial.json", "metrics.json", "last.pt", "phases.csv", "evaluations.json"))
                if (directory / "metrics.json").is_file():
                    if not read(directory / "metrics.json").get("all_requested_updates_executed"):
                        missing.append(str(directory.relative_to(root)) + ": requested optimizer budget not executed")
                if (directory / "evaluations.json").is_file():
                    for iteration, flights in read(directory / "evaluations.json")["evaluations"].items():
                        for start in flights:
                            evaluation = directory / f"evaluation_{int(iteration):06d}"
                            candidates = (evaluation / f"flight_start_{start}_compact.npz", evaluation / "evaluation_compact.npz")
                            if not any(path.is_file() for path in candidates):
                                missing.append(str(candidates[0].relative_to(root)))
    command_paths = list((root / "commands").glob("*.json")) + list((root / "backend/commands").glob("*.json"))
    for path in sorted(command_paths):
        if read(path).get("status") == "running":
            missing.append(str(path.relative_to(root)) + ": command still running")
    return missing


def disposition(name):
    p = PurePosixPath(name)
    if p.suffix == ".pt":
        if p.parts[:2] == ("fixed", "data") or p.parent.name == "data":
            return False, "large replay retained locally; regenerate with recorded collection command"
        return (True, "final checkpoint") if p.name == "last.pt" else (False, "intermediate checkpoint retained locally")
    if p.suffix == ".npz":
        if p.parts[0] == "backend" and "compact" not in p.stem:
            return False, "full backend states retained locally; compact primary-metric evidence archived"
        return True, "compact flight evidence or original nominal rollout"
    if p.suffix.lower() in TEXT_EXTENSIONS:
        return True, "metadata, commands, source hashes, logs or tables (including failed attempts)"
    return False, "non-evidence or transient file retained locally"


def group(name):
    parts = PurePosixPath(name).parts
    if parts[:2] in (("fixed", "wm"), ("fixed", "actor")) and len(parts) >= 4:
        key = "-".join(parts[:4])
    elif parts[0] == "backend" and len(parts) >= 3:
        key = "-".join(parts[:3])
    else:
        key = parts[0] if len(parts) > 1 else "metadata"
    return re.sub(r"[^a-zA-Z0-9_-]", "_", key)[:90]


def reject_credentials(path, name):
    require(not SECRET_NAMES.search(name) and Path(name).name != ".env", f"Potential credential file cannot be archived: {name}")
    if path.suffix.lower() in TEXT_EXTENSIONS:
        # Stream text so large failed-attempt logs do not become a memory spike.
        with path.open(errors="replace") as stream:
            for line in stream:
                require(not re.search(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?i:authorization\s*:\s*(?:bearer|basic)\s+\S+)", line),
                        f"Potential credential content cannot be archived: {name}")
    if path.suffix.lower() != ".json":
        return
    value = read(path)

    def walk(item):
        if isinstance(item, dict):
            for key, v in item.items():
                require(not (SECRET_KEYS.fullmatch(key) and v), f"Potential credential field in {name}: {key}")
                walk(v)
        elif isinstance(item, list):
            for v in item:
                walk(v)

    walk(value)
    if any(part in {"source-manifests", "source-snapshots", ".source-snapshots"} for part in Path(name).parts):
        require(isinstance(value, dict) and "files_sha256" in value, f"Source snapshot must contain hashes only: {name}")
        require(set(value) <= {"checkout_commit", "files_sha256", "source_root"}, f"Unexpected source snapshot contents: {name}")
        require(all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in value["files_sha256"].values()),
                f"Invalid source snapshot hashes: {name}")


def inventory(root, hashing):
    rows = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name not in CACHE_NAMES)
        for name in dirs:
            require(not (Path(directory) / name).is_symlink(), f"Symlink output directory: {directory}/{name}")
        for base in sorted(files):
            path = Path(directory) / base
            name = path.relative_to(root).as_posix()
            safe_name(name)
            require(stat.S_ISREG(path.lstat().st_mode), f"Only regular raw files supported: {name}")
            include, reason = disposition(name)
            if include:
                reject_credentials(path, name)
            rows[name] = {"bytes": path.stat().st_size, "archived": include, "reason": reason}
            if hashing:
                rows[name]["sha256"] = sha(path)
    return dict(sorted(rows.items()))


def size_plan(rows, maximum):
    require(1024**2 <= maximum <= MAX_PART, "Archive size limit must be between 1 and 80 MiB")
    groups = {}
    for name, entry in rows.items():
        if entry["archived"]:
            groups.setdefault(group(name), []).append(name)
    parts = []
    # Reserve 1 MiB for gzip expansion and tar end blocks; per-file allowance
    # covers headers, long-path PAX records and block padding conservatively.
    capacity = maximum - 1024**2
    require(capacity > 0, "Archive limit must exceed 1 MiB")
    for label, names in sorted(groups.items()):
        current, estimated, part = [], 0, 0
        for name in names:
            cost = 4096 + math.ceil(rows[name]["bytes"] / 512) * 512
            require(cost < capacity, f"One member exceeds the safe part budget: {name}; use a reviewed external checkpoint split")
            if current and estimated + cost >= capacity:
                parts.append({"path": f"{label}-part{part:03d}.tar.gz", "members": current,
                              "uncompressed_file_bytes": sum(rows[n]["bytes"] for n in current), "tar_size_upper_estimate": estimated})
                current, estimated, part = [], 0, part + 1
            current.append(name)
            estimated += cost
        if current:
            parts.append({"path": f"{label}-part{part:03d}.tar.gz", "members": current,
                          "uncompressed_file_bytes": sum(rows[n]["bytes"] for n in current), "tar_size_upper_estimate": estimated})
    return parts


def regeneration(root, rows):
    datasets = []
    for name, entry in rows.items():
        p = PurePosixPath(name)
        if p.parts[:2] != ("fixed", "data") or p.suffix != ".pt":
            continue
        match = re.fullmatch(r"seed(\d+)\.pt", p.name)
        require(match, f"Unexpected replay name: {name}")
        seed = int(match[1])
        command = root / f"commands/collect-s{seed}.json"
        original = read(command).get("argv") if command.is_file() else None
        metadata = root / p.with_suffix(".json")
        value = read(metadata) if metadata.is_file() else {}
        behavior_sha = value.get("behavior_checkpoint_sha256")
        behavior_members = [member for member, item in rows.items()
                            if behavior_sha is not None and item["sha256"] == behavior_sha and item["archived"]]
        preferred = "preparation/training/last.pt"
        behavior_member = preferred if preferred in behavior_members else next(iter(behavior_members), None)
        behavior_argument = ("<UNPACK_ROOT>/" + behavior_member if behavior_member else
                             "<BEHAVIOR_CHECKPOINT_MATCHING_RECORDED_SHA256>")
        datasets.append({"path": name, "bytes": entry["bytes"], "sha256": entry["sha256"],
                         "retained_in_complete_local_outputs": True, "original_command_record": str(command.relative_to(root)),
                         "original_argv": original, "transition_hashes": value.get("transition_hashes"),
                         "behavior_checkpoint_sha256": behavior_sha, "archived_behavior_checkpoint": behavior_member,
                         "portable_regeneration_argv": ["python", "-m", "reproduction.causal.training", "collect",
                            "--behavior-ckpt", behavior_argument, "--out", f"<NEW_ROOT>/{name}",
                            "--data-dir", "reproduction/data/drone_racing", "--seed", str(seed),
                            "--train-envs", str(value.get("train_envs", 1024)), "--test-envs", str(value.get("test_envs", 256)),
                            "--steps", str(value.get("steps", 1024)), "--noise", str(value.get("exploration_noise", 0.1))]})
    return {"schema": "quadrotor-replay-regeneration-v1", "datasets": datasets,
            "requirements": "Use this repository's recorded source, flight NPZ SHA, package/image versions and GPU/runtime. Replace placeholders; write to a NEW_ROOT, never overwrite immutable evidence.",
            "comparison": "Compare transition_hashes, not serialized-file SHA after regeneration: elapsed-time and absolute-path metadata can differ. Regeneration is not a claim of hardware-independent bitwise identity.",
            "local_retention": "All original replays, intermediate checkpoints and backend full-state NPZ remain in the complete local outputs; none are removed by this tool."}


class HashReader:
    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def read(self, size=-1):
        value = self.stream.read(size)
        self.digest.update(value)
        return value


def make_part(root, target, part, rows, maximum):
    temporary = target.with_suffix(target.suffix + ".partial")
    with temporary.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as zipped:
            with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for name in part["members"]:
                    path, entry = root / name, rows[name]
                    require(stat.S_ISREG(path.lstat().st_mode), f"Raw file type changed while archiving: {name}")
                    require(path.stat().st_size == entry["bytes"], f"Raw file size changed while archiving: {name}")
                    info = tarfile.TarInfo(name)
                    info.size, info.mode, info.mtime = entry["bytes"], 0o644, 0
                    with path.open("rb") as source:
                        reader = HashReader(source)
                        archive.addfile(info, reader)
                        require(reader.digest.hexdigest() == entry["sha256"], f"Raw file changed while archiving: {name}")
    require(temporary.stat().st_size < maximum, f"Compressed archive exceeds limit: {temporary}")
    require(not target.exists(), f"Refusing to overwrite archive: {target}")
    temporary.rename(target)
    return {"path": target.name, "bytes": target.stat().st_size, "sha256": sha(target),
            "member_count": len(part["members"]), "uncompressed_file_bytes": part["uncompressed_file_bytes"]}


def create(root, artifacts, dry_run=False, maximum=MAX_PART):
    root, artifacts = no_symlink_parents(root), no_symlink_parents(artifacts)
    require(root.is_dir(), f"Missing complete local output directory: {root}")
    require(not artifacts.is_relative_to(root), "Artifacts must be outside the raw output root")
    missing = formal_completion(root)
    if not dry_run:
        require(not missing, "Formal experiments are incomplete:\n" + "\n".join(missing))
        require(not artifacts.exists(), f"Refusing to overwrite artifact directory: {artifacts}")
    rows = inventory(root, hashing=not dry_run)
    parts = size_plan(rows, maximum)
    plan = {"dry_run": dry_run, "root": str(root), "artifacts": str(artifacts), "formal_missing": missing,
            "raw_files": len(rows), "raw_bytes_excluding_caches": sum(v["bytes"] for v in rows.values()),
            "archived_files": sum(v["archived"] for v in rows.values()),
            "archived_uncompressed_bytes": sum(v["bytes"] for v in rows.values() if v["archived"]),
            "local_only_bytes": sum(v["bytes"] for v in rows.values() if not v["archived"]),
            "strict_part_size_limit_bytes": maximum, "parts": parts}
    if dry_run:
        return plan
    artifacts.mkdir(parents=True, exist_ok=False)
    archives, members = [], {}
    for part in parts:
        print(f"ARCHIVE {part['path']} files={len(part['members'])} raw_bytes={part['uncompressed_file_bytes']}", flush=True)
        archives.append(make_part(root, artifacts / part["path"], part, rows, maximum))
        for name in part["members"]:
            rows[name]["archive"] = part["path"]
            members[name] = {"archive": part["path"], "bytes": rows[name]["bytes"], "sha256": rows[name]["sha256"]}
    write(artifacts / "raw-files.json", {"schema": "quadrotor-complete-raw-inventory-v1", "local_root_at_creation": str(root),
          "excluded_cache_directory_names": sorted(CACHE_NAMES), "complete_local_outputs_retained": True, "files": rows})
    write(artifacts / "regeneration.json", regeneration(root, rows))
    write(artifacts / "size-plan.json", plan)
    manifest = {"schema": SCHEMA, "created_unix": time.time(), "root_layout": "All member names are relative to the experiment root; unpack directly into the --root passed to both causal analysis entry points.",
                "archives": archives, "members": members, "strict_part_size_limit_bytes": maximum,
                "raw_manifest": {"path": "raw-files.json", "sha256": sha(artifacts / "raw-files.json")},
                "regeneration": {"path": "regeneration.json", "sha256": sha(artifacts / "regeneration.json")},
                "size_plan": {"path": "size-plan.json", "sha256": sha(artifacts / "size-plan.json")},
                "archiver_sha256": sha(Path(__file__)), "no_raw_files_deleted": True,
                "omissions": "Large replay, intermediate checkpoints, backend full-state NPZ and transient files are hashed in raw-files.json and remain local. Compact flight evidence and every last.pt are archived; cache trees are omitted."}
    write(artifacts / "manifest.json", manifest)
    verify(artifacts)
    return {**plan, "created": True, "manifest_sha256": sha(artifacts / "manifest.json")}


def load_manifest(artifacts):
    artifacts = no_symlink_parents(artifacts)
    manifest = artifacts / "manifest.json"
    require(not manifest.is_symlink() and manifest.is_file(), "Manifest must be a regular file")
    index = read(manifest)
    require(index["schema"] == SCHEMA, "Unknown causal archive manifest schema")
    require(0 < index["strict_part_size_limit_bytes"] <= MAX_PART, "Unsafe archive size bound")
    names = set()
    for part in index["archives"]:
        p = safe_name(part["path"])
        require(len(p.parts) == 1 and part["path"] not in names, "Duplicate or nested archive filename")
        require(0 < part["bytes"] < index["strict_part_size_limit_bytes"], "Archive exceeds declared size limit")
        names.add(part["path"])
    for name, entry in index["members"].items():
        safe_name(name)
        require(entry["archive"] in names and isinstance(entry["bytes"], int) and entry["bytes"] >= 0,
                f"Invalid member metadata: {name}")
        require(re.fullmatch("[0-9a-f]{64}", entry["sha256"]), f"Invalid member digest: {name}")
    for part in index["archives"]:
        entries = [entry for entry in index["members"].values() if entry["archive"] == part["path"]]
        require(len(entries) == part["member_count"] and sum(entry["bytes"] for entry in entries) == part["uncompressed_file_bytes"],
                f"Part member totals disagree: {part['path']}")
        estimated = sum(4096 + math.ceil(entry["bytes"] / 512) * 512 for entry in entries)
        require(estimated < index["strict_part_size_limit_bytes"] - 1024**2, "Declared uncompressed part exceeds producer's safe bound")
    for key in ("raw_manifest", "regeneration", "size_plan"):
        metadata = index[key]
        name = safe_name(metadata["path"])
        require(len(name.parts) == 1, "Nested index metadata path")
        path = artifacts / name
        require(not path.is_symlink() and path.is_file() and sha(path) == metadata["sha256"], f"Index metadata changed: {name}")
    raw = read(artifacts / index["raw_manifest"]["path"])["files"]
    require({name for name, entry in raw.items() if entry["archived"]} == set(index["members"]),
            "Raw inventory and archived members differ")
    for name, entry in raw.items():
        safe_name(name)
        require(isinstance(entry["bytes"], int) and entry["bytes"] >= 0 and re.fullmatch("[0-9a-f]{64}", entry["sha256"]),
                f"Invalid raw-file metadata: {name}")
        if entry["archived"]:
            require(all(entry[key] == index["members"][name][key] for key in ("bytes", "sha256", "archive")),
                    f"Raw inventory and member metadata disagree: {name}")
    return artifacts, index


def checked_target(destination, name):
    target = destination.joinpath(*safe_name(name).parts)
    no_symlink_parents(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    no_symlink_parents(target)
    require(target.resolve().is_relative_to(destination.resolve()), "Unpack target escapes destination")
    return target


def inspect_parts(artifacts, index, destination=None):
    seen = set()
    for part in index["archives"]:
        path = artifacts / part["path"]
        require(not path.is_symlink() and path.is_file(), f"Archive must be a regular file: {path}")
        require(path.stat().st_size == part["bytes"] and sha(path) == part["sha256"], f"Archive hash/size changed: {path}")
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                name = member.name
                safe_name(name)
                require(member.isfile() and not member.issym() and not member.islnk(), f"Non-regular archive member: {name}")
                require(name not in seen and name in index["members"], f"Duplicate or unlisted archive member: {name}")
                entry = index["members"][name]
                require(entry["archive"] == part["path"] and member.size == entry["bytes"], f"Member size/part mismatch: {name}")
                target, output = None, None
                if destination is not None:
                    target = checked_target(destination, name)
                    if target.exists():
                        require(target.is_file() and sha(target) == entry["sha256"], f"Existing evidence differs: {name}")
                    else:
                        # Exclusive creation refuses a preexisting symlink or file.
                        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
                        output = os.fdopen(descriptor, "wb")
                h, written = hashlib.sha256(), 0
                try:
                    with archive.extractfile(member) as stream:
                        for block in iter(lambda: stream.read(8 << 20), b""):
                            h.update(block)
                            written += len(block)
                            if output is not None:
                                output.write(block)
                    require(written == entry["bytes"] and h.hexdigest() == entry["sha256"], f"Member hash mismatch: {name}")
                except BaseException:
                    if output is not None:
                        output.close()
                        target.unlink()
                        output = None
                    raise
                finally:
                    if output is not None:
                        output.close()
                seen.add(name)
    require(seen == set(index["members"]), "Manifest members missing from archives")
    return len(seen)


def verify(artifacts, raw_root=None, unpacked=None):
    artifacts, index = load_manifest(artifacts)
    count = inspect_parts(artifacts, index)
    raw_count = 0
    if raw_root is not None:
        root = no_symlink_parents(raw_root)
        for name, entry in read(artifacts / index["raw_manifest"]["path"])["files"].items():
            path = root.joinpath(*safe_name(name).parts)
            no_symlink_parents(path)
            require(path.is_file() and path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"], f"Local raw file changed: {name}")
            raw_count += 1
    if unpacked is not None:
        destination = no_symlink_parents(unpacked)
        for name, entry in index["members"].items():
            path = destination.joinpath(*safe_name(name).parts)
            no_symlink_parents(path)
            require(path.is_file() and path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"], f"Unpacked member changed: {name}")
    return {"verified": True, "archives": len(index["archives"]), "members": count,
            "complete_local_raw_files_verified": raw_count, "manifest_sha256": sha(artifacts / "manifest.json")}


def unpack(artifacts, destination):
    artifacts, index = load_manifest(artifacts)
    destination = no_symlink_parents(destination)
    require(not destination.is_relative_to(artifacts), "Unpack destination must be outside the archive directory")
    destination.mkdir(parents=True, exist_ok=True)
    existing = inventory(destination, hashing=False)
    require(set(existing) <= set(index["members"]), "Unpack destination contains files outside this archive manifest")
    # Verify every archive/member before writing any output file.
    inspect_parts(artifacts, index)
    count = inspect_parts(artifacts, index, destination)
    return {"unpacked": True, "root": str(destination), "members": count,
            "analysis_commands": [["python", "-m", "reproduction.causal.analyze", "--root", str(destination)],
                                  ["python", "-m", "reproduction.causal.analysis_backend", "--root", str(destination)]]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    c = commands.add_parser("create")
    c.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    c.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--max-part-mib", type=int, default=80)
    v = commands.add_parser("verify")
    v.add_argument("--root", type=Path, help="also verify every original local non-cache file, including omitted large files")
    v.add_argument("--unpacked", type=Path)
    u = commands.add_parser("unpack")
    u.add_argument("--dest", type=Path, default=REPO / "reproduction/evidence/causal-20261211")
    for command in (v, u):
        command.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    args = p.parse_args()
    if args.command == "create":
        result = create(args.root, args.artifacts, args.dry_run, args.max_part_mib * 1024**2)
    elif args.command == "verify":
        result = verify(args.artifacts, args.root, args.unpacked)
    else:
        result = unpack(args.artifacts, args.dest)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
