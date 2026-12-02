from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo

from aero_rlmpc.utils._validation import (
    as_bool,
    as_integer,
    as_mapping,
    as_string,
    check_keys,
    validated,
)
from aero_rlmpc.utils.config import ConfigError, config_hash

MANIFEST_FILE = "manifest.json"
LOCAL_TIMEZONE = "America/New_York"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_INTERRUPTED = "interrupted"
STATUSES = (STATUS_RUNNING, STATUS_COMPLETED, STATUS_INTERRUPTED)
PACKAGES = ("numpy", "torch", "stable-baselines3", "gymnasium", "cvxpy", "clarabel")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GIT_TIMEOUT_SECONDS = 10.0
_REQUIRED_KEYS = (
    "controller",
    "training_seed",
    "config_hash",
    "git_commit",
    "git_dirty",
    "packages",
    "cpu",
    "device",
    "timezone",
    "started_utc",
    "started_local",
    "ended_utc",
    "ended_local",
    "steps_completed",
    "total_timesteps",
    "status",
    "checkpoints",
    "resumes",
    "config_dir",
    "details",
)


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def cpu_info() -> dict[str, Any]:
    return {
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
        "platform": platform.platform(),
    }


def _git(arguments: list[str], cwd: str | os.PathLike[str] | None) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=_REPO_ROOT if cwd is None else cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def git_commit(cwd: str | os.PathLike[str] | None = None) -> str | None:
    return _git(["rev-parse", "HEAD"], cwd) or None


def git_dirty(cwd: str | os.PathLike[str] | None = None) -> bool | None:
    status = _git(["status", "--porcelain"], cwd)
    return None if status is None else bool(status)


def timestamps(now: datetime | None = None) -> tuple[str, str]:
    moment = datetime.now(UTC) if now is None else now
    if moment.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    utc = moment.astimezone(UTC)
    return utc.isoformat(), utc.astimezone(ZoneInfo(LOCAL_TIMEZONE)).isoformat()


def _stamp(name: str, value: object, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be an ISO 8601 string, got {type(value).__name__}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO 8601 string, got {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must include a UTC offset, got {value!r}")
    return value


def _count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class RunManifest:
    controller: str
    training_seed: int
    config_hash: str
    git_commit: str | None
    git_dirty: bool | None
    packages: Mapping[str, str | None]
    cpu: Mapping[str, Any]
    device: str
    started_utc: str
    started_local: str
    total_timesteps: int
    timezone: str = LOCAL_TIMEZONE
    ended_utc: str | None = None
    ended_local: str | None = None
    steps_completed: int = 0
    status: str = STATUS_RUNNING
    checkpoints: tuple[str, ...] = ()
    resumes: int = 0
    config_dir: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("controller", "config_hash", "device", "timezone"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        for name in ("training_seed", "total_timesteps", "steps_completed", "resumes"):
            _count(name, getattr(self, name))
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {list(STATUSES)}, got {self.status!r}")
        for name in ("git_commit", "config_dir"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a string or None, got {type(value).__name__}")
        if self.git_dirty is not None and not isinstance(self.git_dirty, bool):
            raise TypeError(
                f"git_dirty must be a bool or None, got {type(self.git_dirty).__name__}"
            )
        _stamp("started_utc", self.started_utc)
        _stamp("started_local", self.started_local)
        _stamp("ended_utc", self.ended_utc, optional=True)
        _stamp("ended_local", self.ended_local, optional=True)
        if isinstance(self.checkpoints, str | bytes) or not all(
            isinstance(item, str) for item in self.checkpoints
        ):
            raise TypeError("checkpoints must be a sequence of strings")
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))
        for name in ("packages", "cpu", "details"):
            frozen = MappingProxyType(dict(as_mapping(getattr(self, name), name)))
            object.__setattr__(self, name, frozen)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "controller": self.controller,
            "training_seed": self.training_seed,
            "config_hash": self.config_hash,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "packages": dict(self.packages),
            "cpu": dict(self.cpu),
            "device": self.device,
            "timezone": self.timezone,
            "started_utc": self.started_utc,
            "started_local": self.started_local,
            "ended_utc": self.ended_utc,
            "ended_local": self.ended_local,
            "steps_completed": self.steps_completed,
            "total_timesteps": self.total_timesteps,
            "status": self.status,
            "checkpoints": list(self.checkpoints),
            "resumes": self.resumes,
            "config_dir": self.config_dir,
            "details": dict(self.details),
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any], name: str = "manifest") -> RunManifest:
        def build() -> RunManifest:
            section = as_mapping(mapping, "manifest")
            check_keys(section, "manifest", _REQUIRED_KEYS)
            checkpoints = section["checkpoints"]
            if not isinstance(checkpoints, list):
                raise ConfigError(f"manifest.checkpoints must be a list, got {checkpoints!r}")
            dirty = section["git_dirty"]
            return cls(
                controller=as_string(section["controller"], "manifest.controller"),
                training_seed=as_integer(section["training_seed"], "manifest.training_seed"),
                config_hash=as_string(section["config_hash"], "manifest.config_hash"),
                git_commit=_optional(section["git_commit"], as_string, "manifest.git_commit"),
                git_dirty=None if dirty is None else as_bool(dirty, "manifest.git_dirty"),
                packages=as_mapping(section["packages"], "manifest.packages"),
                cpu=as_mapping(section["cpu"], "manifest.cpu"),
                device=as_string(section["device"], "manifest.device"),
                started_utc=as_string(section["started_utc"], "manifest.started_utc"),
                started_local=as_string(section["started_local"], "manifest.started_local"),
                total_timesteps=as_integer(section["total_timesteps"], "manifest.total_timesteps"),
                timezone=as_string(section["timezone"], "manifest.timezone"),
                ended_utc=_optional(section["ended_utc"], as_string, "manifest.ended_utc"),
                ended_local=_optional(section["ended_local"], as_string, "manifest.ended_local"),
                steps_completed=as_integer(section["steps_completed"], "manifest.steps_completed"),
                status=as_string(section["status"], "manifest.status"),
                checkpoints=tuple(checkpoints),
                resumes=as_integer(section["resumes"], "manifest.resumes"),
                config_dir=_optional(section["config_dir"], as_string, "manifest.config_dir"),
                details=as_mapping(section["details"], "manifest.details"),
            )

        return validated(name, build)


def _optional(value: object, convert: Any, where: str) -> Any:
    return None if value is None else convert(value, where)


def new_manifest(
    controller: str,
    training_seed: int,
    resolved_config: Mapping[str, Any],
    total_timesteps: int,
    device: str,
    config_dir: str | os.PathLike[str] | None = None,
    details: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    repo_dir: str | os.PathLike[str] | None = None,
) -> RunManifest:
    started_utc, started_local = timestamps(now)
    return RunManifest(
        controller=controller,
        training_seed=training_seed,
        config_hash=config_hash(resolved_config),
        git_commit=git_commit(repo_dir),
        git_dirty=git_dirty(repo_dir),
        packages=package_versions(),
        cpu=cpu_info(),
        device=device,
        started_utc=started_utc,
        started_local=started_local,
        total_timesteps=total_timesteps,
        config_dir=None if config_dir is None else os.fspath(config_dir),
        details={} if details is None else details,
    )


def finish(
    manifest: RunManifest, status: str, steps_completed: int, now: datetime | None = None
) -> RunManifest:
    ended_utc, ended_local = timestamps(now)
    return dataclasses.replace(
        manifest,
        status=status,
        steps_completed=steps_completed,
        ended_utc=ended_utc,
        ended_local=ended_local,
    )


def manifest_path(run_dir: str | os.PathLike[str]) -> Path:
    return Path(run_dir) / MANIFEST_FILE


def write_manifest(run_dir: str | os.PathLike[str], manifest: RunManifest) -> Path:
    target = manifest_path(run_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f"{MANIFEST_FILE}.", suffix=".tmp")
    try:
        with open(handle, "w", encoding="utf-8", newline="") as stream:
            json.dump(manifest.to_mapping(), stream, indent=2)
            stream.write("\n")
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return target


def read_manifest(run_dir: str | os.PathLike[str]) -> RunManifest:
    path = manifest_path(run_dir)
    try:
        with open(path, encoding="utf-8") as stream:
            document = json.load(stream)
    except FileNotFoundError as exc:
        raise ConfigError(f"manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
    return RunManifest.from_mapping(document, name=str(path))


def update_manifest(run_dir: str | os.PathLike[str], **changes: Any) -> RunManifest:
    manifest = dataclasses.replace(read_manifest(run_dir), **changes)
    write_manifest(run_dir, manifest)
    return manifest
