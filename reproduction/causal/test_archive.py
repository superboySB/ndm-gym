"""CPU checks for immutable archives, omissions and untrusted extraction paths."""

import io
import json
import tarfile

import pytest

from reproduction.causal import archive


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    root, artifacts = tmp_path / "outputs", tmp_path / "artifacts"
    (root / "nested").mkdir(parents=True)
    (root / "nested/config.json").write_text('{"seed": 0}\n')
    (root / "nested/last.pt").write_bytes(b"opaque-checkpoint-no-unpickling")
    (root / "nested/actor_000001.pt").write_bytes(b"intermediate")
    (root / "fixed/data").mkdir(parents=True)
    (root / "fixed/data/seed0.pt").write_bytes(b"large-replay")
    (root / "fixed/data/seed0.json").write_text('{"train_envs": 2, "test_envs": 1, "steps": 4}\n')
    (root / "backend/online/seed0/physics/evaluation_000001").mkdir(parents=True)
    flight = root / "backend/online/seed0/physics/evaluation_000001"
    (flight / "flight_start_0.npz").write_bytes(b"large-full-state-movie")
    (flight / "flight_start_0_compact.npz").write_bytes(b"compact-distance-evidence")
    (root / "failed-smoke").mkdir()
    (root / "failed-smoke/state.json").write_text('{"status": "failed"}\n')
    (root / "failed-smoke/stdout.log").write_text("Failure retained\n")
    (root / ".cache").mkdir()
    (root / ".cache/ephemeral.bin").write_bytes(b"not in inventory")
    monkeypatch.setattr(archive, "formal_completion", lambda _: [])
    archive.create(root, artifacts)
    return root, artifacts


def test_round_trip_keeps_relative_layout_and_complete_inventory(evidence, tmp_path):
    root, artifacts = evidence
    inventory = archive.read(artifacts / "raw-files.json")["files"]
    assert "fixed/data/seed0.pt" in inventory and not inventory["fixed/data/seed0.pt"]["archived"]
    assert not any(".cache" in name for name in inventory)
    assert not inventory["nested/actor_000001.pt"]["archived"]
    assert not inventory["backend/online/seed0/physics/evaluation_000001/flight_start_0.npz"]["archived"]
    assert inventory["failed-smoke/stdout.log"]["archived"]
    assert archive.verify(artifacts, raw_root=root)["complete_local_raw_files_verified"] == len(inventory)
    destination = tmp_path / "unpacked"
    result = archive.unpack(artifacts, destination)
    assert (destination / "nested/last.pt").read_bytes() == (root / "nested/last.pt").read_bytes()
    assert not (destination / "fixed/data/seed0.pt").exists()
    assert result["analysis_commands"][0][-1] == str(destination)
    assert archive.verify(artifacts, unpacked=destination)["verified"]
    archive.unpack(artifacts, destination)  # Hash-identical evidence may be checked again.
    with pytest.raises(ValueError, match="overwrite"):
        archive.create(root, artifacts)


def rewrite_part(artifacts, members):
    manifest = archive.read(artifacts / "manifest.json")
    part = manifest["archives"][0]
    path = artifacts / part["path"]
    with tarfile.open(path, "w:gz") as stream:
        for info, value in members:
            stream.addfile(info, io.BytesIO(value))
    part.update(bytes=path.stat().st_size, sha256=archive.sha(path))
    (artifacts / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("kind", ("traversal", "symlink", "hardlink", "unlisted"))
def test_untrusted_members_never_escape_or_create_output(evidence, tmp_path, kind):
    _, artifacts = evidence
    info = tarfile.TarInfo("../escape" if kind == "traversal" else "safe-name")
    info.size = 1
    if kind in ("symlink", "hardlink"):
        info.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
        info.linkname, info.size = "../../outside", 0
    rewrite_part(artifacts, [(info, b"x")])
    destination = tmp_path / "unpacked"
    with pytest.raises(ValueError):
        archive.unpack(artifacts, destination)
    assert not (tmp_path / "escape").exists()
    assert not list(destination.rglob("*"))


def test_destination_symlink_and_manifest_symlink_are_rejected(evidence, tmp_path):
    _, artifacts = evidence
    destination = tmp_path / "unpacked"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "nested").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        archive.unpack(artifacts, destination)
    original = artifacts / "manifest.json"
    copied = tmp_path / "manifest-copy.json"
    copied.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(copied)
    with pytest.raises(ValueError, match="regular"):
        archive.verify(artifacts)


def test_archive_and_member_corruption_are_both_detected(evidence, tmp_path):
    _, artifacts = evidence
    manifest = archive.read(artifacts / "manifest.json")
    part = artifacts / manifest["archives"][0]["path"]
    raw = bytearray(part.read_bytes())
    raw[len(raw) // 2] ^= 1
    part.write_bytes(raw)
    with pytest.raises(ValueError, match="hash/size"):
        archive.verify(artifacts)
    name, entry = next((name, entry) for name, entry in manifest["members"].items()
                       if entry["archive"] == manifest["archives"][0]["path"])
    info = tarfile.TarInfo(name)
    info.size = entry["bytes"]
    rewrite_part(artifacts, [(info, b"X" * info.size)])
    with pytest.raises(ValueError, match="Member hash"):
        archive.verify(artifacts)


def test_inventory_rejects_credentials_and_raw_symlinks(tmp_path):
    (tmp_path / "metadata.json").write_text('{"api_key": "sensitive-value"}')
    with pytest.raises(ValueError, match="credential"):
        archive.inventory(tmp_path, hashing=False)
    (tmp_path / "metadata.json").unlink()
    (tmp_path / "link.log").symlink_to("/etc/passwd")
    with pytest.raises(ValueError, match="regular"):
        archive.inventory(tmp_path, hashing=False)


def test_plan_splits_before_size_limit_and_dry_run_never_writes(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "artifacts"
    root.mkdir()
    for i in range(3):
        (root / f"attempt{i}.log").write_bytes(b"x" * (1024**2))
    plan = archive.create(root, output, dry_run=True, maximum=3 * 1024**2)
    assert len(plan["parts"]) == 3
    assert not output.exists()
    assert plan["formal_missing"]
    with pytest.raises(ValueError, match="incomplete"):
        archive.create(root, output)
