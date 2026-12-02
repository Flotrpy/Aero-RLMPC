from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.evaluation import manifest as manifest_module
from aero_rlmpc.evaluation.manifest import (
    LOCAL_TIMEZONE,
    PACKAGES,
    RunManifest,
    cpu_info,
    finish,
    git_commit,
    git_dirty,
    manifest_path,
    new_manifest,
    package_versions,
    read_manifest,
    timestamps,
    update_manifest,
    write_manifest,
)
from aero_rlmpc.utils import ConfigError, config_hash

WINTER = datetime(2026, 12, 2, 15, 30, 0, tzinfo=UTC)
SUMMER = datetime(2026, 7, 2, 15, 30, 0, tzinfo=UTC)


def make(**overrides: Any) -> RunManifest:
    return new_manifest(
        "ppo", 3, {"a": 1}, 1000, "cpu", details={"k": [1, 2]}, now=WINTER, **overrides
    )


def init_repo(path: Path) -> str:
    def run(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments],
            cwd=path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout.strip()

    run("init")
    run("commit", "--allow-empty", "-m", "init")
    return run("rev-parse", "HEAD")


def test_timestamps_report_utc_and_new_york() -> None:
    utc, local = timestamps(WINTER)
    assert utc == "2026-12-02T15:30:00+00:00"
    assert local == "2026-12-02T10:30:00-05:00"
    utc, local = timestamps(SUMMER)
    assert local == "2026-07-02T11:30:00-04:00"
    assert datetime.fromisoformat(utc) == datetime.fromisoformat(local)
    assert LOCAL_TIMEZONE == "America/New_York"


def test_timestamps_accept_other_zones_and_default_to_now() -> None:
    eastern_asia = datetime(2026, 12, 2, 23, 30, tzinfo=timezone(timedelta(hours=8)))
    assert timestamps(eastern_asia)[0] == "2026-12-02T15:30:00+00:00"
    utc, local = timestamps()
    assert utc.endswith("+00:00")
    assert local[-6] in "+-"


def test_timestamps_reject_naive_datetimes() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        timestamps(datetime(2026, 1, 1))


def test_package_versions_and_cpu_info() -> None:
    versions = package_versions()
    assert versions["python"].count(".") == 2
    assert set(versions) == {"python", *PACKAGES}
    assert versions["numpy"]
    assert versions["stable-baselines3"]
    info = cpu_info()
    assert set(info) == {"processor", "cpu_count", "machine", "platform"}
    assert info["platform"]
    json.dumps([versions, info])


def test_missing_packages_are_recorded_as_null(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(name: str) -> str:
        raise manifest_module.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(manifest_module.metadata, "version", fail)
    versions = package_versions()
    assert versions["numpy"] is None
    assert versions["python"]


def test_git_commit_and_dirty_flag_in_a_repository(tmp_path: Path) -> None:
    expected = init_repo(tmp_path)
    assert git_commit(tmp_path) == expected
    assert git_dirty(tmp_path) is False
    (tmp_path / "file.txt").write_text("x", encoding="utf-8")
    assert git_dirty(tmp_path) is True


def test_git_commit_of_this_checkout(repo_root: Path) -> None:
    if not (repo_root / ".git").exists():
        pytest.skip("not a git checkout")
    sha = git_commit()
    assert sha is not None
    assert len(sha) in (40, 64)
    int(sha, 16)


def test_git_outside_a_repository_gives_none(tmp_path: Path) -> None:
    assert git_commit(tmp_path) is None
    assert git_dirty(tmp_path) is None


def test_missing_git_is_tolerated(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("git")

    monkeypatch.setattr(manifest_module.subprocess, "run", missing)
    assert git_commit() is None
    assert git_dirty() is None
    manifest = make()
    assert manifest.git_commit is None
    assert manifest.git_dirty is None


def test_git_timeout_is_tolerated(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(*args: object, **kwargs: object) -> object:
        raise subprocess.TimeoutExpired("git", 1.0)

    monkeypatch.setattr(manifest_module.subprocess, "run", slow)
    assert git_commit() is None


def test_empty_git_output_is_treated_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def empty(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="\n")

    monkeypatch.setattr(manifest_module.subprocess, "run", empty)
    assert git_commit() is None
    assert git_dirty() is False


def test_new_manifest_records_provenance(tmp_path: Path) -> None:
    manifest = new_manifest(
        "ppo", 3, {"a": 1}, 1000, "cpu", config_dir=tmp_path, now=WINTER, repo_dir=tmp_path
    )
    assert manifest.config_hash == config_hash({"a": 1})
    assert manifest.controller == "ppo"
    assert manifest.training_seed == 3
    assert manifest.status == "running"
    assert manifest.steps_completed == 0
    assert manifest.checkpoints == ()
    assert manifest.started_utc == "2026-12-02T15:30:00+00:00"
    assert manifest.started_local == "2026-12-02T10:30:00-05:00"
    assert manifest.timezone == "America/New_York"
    assert manifest.ended_utc is None
    assert manifest.config_dir == os.fspath(tmp_path)
    assert manifest.packages["python"]
    assert manifest.git_commit is None


def test_new_manifest_in_a_repository_records_the_commit(tmp_path: Path) -> None:
    expected = init_repo(tmp_path)
    manifest = new_manifest("ppo", 0, {}, 10, "cpu", repo_dir=tmp_path)
    assert manifest.git_commit == expected
    assert manifest.git_dirty is False


def test_manifest_round_trips_through_json(tmp_path: Path) -> None:
    manifest = dataclasses.replace(
        make(), checkpoints=("checkpoints/step_000000000032",), git_commit="a" * 40, git_dirty=True
    )
    path = write_manifest(tmp_path / "run", manifest)
    assert path == manifest_path(tmp_path / "run")
    text = path.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert json.loads(text) == manifest.to_mapping()
    assert read_manifest(tmp_path / "run") == manifest


def test_manifest_fields_are_read_only() -> None:
    manifest = make()
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.status = "completed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        manifest.packages["x"] = "1"  # type: ignore[index]
    assert manifest.details == {"k": [1, 2]}


def test_write_is_atomic_and_leaves_no_temporary_files(tmp_path: Path) -> None:
    write_manifest(tmp_path, make())
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json"]
    write_manifest(tmp_path, finish(make(), "completed", 5, WINTER))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json"]
    assert read_manifest(tmp_path).status == "completed"


def test_failed_replace_keeps_the_previous_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(tmp_path, make())

    def broken(source: str, target: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(manifest_module.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        write_manifest(tmp_path, finish(make(), "completed", 9, WINTER))
    monkeypatch.undo()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json"]
    assert read_manifest(tmp_path).status == "running"


def test_status_transitions() -> None:
    manifest = make()
    done = finish(manifest, "completed", 64, SUMMER)
    assert done.status == "completed"
    assert done.steps_completed == 64
    assert done.ended_utc == "2026-07-02T15:30:00+00:00"
    assert done.ended_local == "2026-07-02T11:30:00-04:00"
    interrupted = finish(manifest, "interrupted", 32)
    assert interrupted.status == "interrupted"
    assert interrupted.ended_utc is not None
    with pytest.raises(ValueError, match="status"):
        finish(manifest, "paused", 1)


def test_update_manifest_rewrites_selected_fields(tmp_path: Path) -> None:
    write_manifest(tmp_path, make())
    updated = update_manifest(tmp_path, steps_completed=32, checkpoints=("c1",))
    assert updated.steps_completed == 32
    assert read_manifest(tmp_path).checkpoints == ("c1",)
    assert read_manifest(tmp_path).controller == "ppo"


def test_read_manifest_rejects_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        read_manifest(tmp_path)
    manifest_path(tmp_path).write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid JSON"):
        read_manifest(tmp_path)
    manifest_path(tmp_path).write_text("[1]", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        read_manifest(tmp_path)


def broken_mapping(key: str, value: object) -> dict[str, Any]:
    mapping = make().to_mapping()
    if value is KeyError:
        del mapping[key]
    else:
        mapping[key] = value
    return mapping


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("controller", KeyError, "missing keys"),
        ("extra", 1, "unknown keys"),
        ("controller", 3, "manifest.controller"),
        ("controller", "", "controller"),
        ("training_seed", "0", "manifest.training_seed"),
        ("training_seed", -1, "training_seed"),
        ("config_hash", None, "manifest.config_hash"),
        ("git_commit", 5, "manifest.git_commit"),
        ("git_dirty", "yes", "manifest.git_dirty"),
        ("packages", [1], "manifest.packages"),
        ("cpu", 1, "manifest.cpu"),
        ("device", 1, "manifest.device"),
        ("timezone", 1, "manifest.timezone"),
        ("started_utc", 1, "manifest.started_utc"),
        ("started_utc", "2026-12-02T15:30:00", "UTC offset"),
        ("started_local", "yesterday", "started_local"),
        ("ended_utc", 5, "manifest.ended_utc"),
        ("ended_local", "2026-12-02T15:30:00", "UTC offset"),
        ("steps_completed", 1.5, "manifest.steps_completed"),
        ("total_timesteps", True, "manifest.total_timesteps"),
        ("status", "paused", "status"),
        ("status", 1, "manifest.status"),
        ("checkpoints", "c1", "manifest.checkpoints"),
        ("checkpoints", [1], "checkpoints"),
        ("resumes", -1, "resumes"),
        ("config_dir", 3, "manifest.config_dir"),
        ("details", 3, "manifest.details"),
    ],
)
def test_loader_rejects_malformed_manifests(key: str, value: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        RunManifest.from_mapping(broken_mapping(key, value))


def test_loader_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="manifest"):
        RunManifest.from_mapping([1])  # type: ignore[arg-type]


def test_direct_construction_validates_types() -> None:
    manifest = make()
    base = {item.name: getattr(manifest, item.name) for item in dataclasses.fields(manifest)}
    for key, value, error in (
        ("git_commit", 5, TypeError),
        ("git_dirty", "x", TypeError),
        ("checkpoints", "ab", TypeError),
        ("training_seed", 1.0, TypeError),
        ("training_seed", -2, ValueError),
        ("started_utc", None, TypeError),
    ):
        with pytest.raises(error, match=key):
            RunManifest(**{**base, key: value})
