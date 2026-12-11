"""Offline checks for mounted-path and GPU isolation boundaries."""
from __future__ import annotations

import pytest

from reproduction.server.prepare_directory import prepare_directory
from reproduction.server.remote_launch import GPU_UUIDS, launch


def test_prepare_rejects_symlink_that_escapes_mount(tmp_path):
    mount, outside = tmp_path / "mount", tmp_path / "outside"
    mount.mkdir()
    outside.mkdir()
    (mount / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="strictly below"):
        prepare_directory(mount, mount / "link" / "new", find_mount=lambda path: mount)
    assert not (outside / "new").exists()


def test_prepare_rejects_missing_mount_before_mkdir(tmp_path):
    mount = tmp_path / "mount"
    mount.mkdir()
    with pytest.raises(ValueError, match="not a filesystem mount"):
        prepare_directory(mount, mount / "new", find_mount=lambda path: tmp_path)
    assert not (mount / "new").exists()


def test_only_assigned_gpus_and_owned_names_allowed_before_docker(monkeypatch):
    monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: pytest.fail("Docker must not run"))
    assert set(GPU_UUIDS) == {"4", "5"}
    with pytest.raises(SystemExit):
        launch({"args": ["--gpu", "0", "--name", "ndm-causal-rejected", "--", "python"]})
    with pytest.raises(ValueError, match="owned ndm-causal-"):
        launch({"args": ["--gpu", "4", "--name", "someone-else", "--", "python"]})


def test_launch_rejects_shell_injection_in_container_name(monkeypatch):
    monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: pytest.fail("Docker must not run"))
    with pytest.raises(ValueError, match="owned ndm-causal-"):
        launch({"args": ["--gpu", "4", "--name", "ndm-causal-test; touch /tmp/injected", "--", "python"]})
