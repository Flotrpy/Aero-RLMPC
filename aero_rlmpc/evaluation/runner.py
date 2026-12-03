from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aero_rlmpc.controllers.base import Controller
from aero_rlmpc.dynamics import clip_action
from aero_rlmpc.envs import DescentEnv, default_config_dir, make_env
from aero_rlmpc.evaluation.metrics import (
    METRIC_COLUMNS,
    EpisodeMetrics,
    EpisodeTrace,
    compute_metrics,
)
from aero_rlmpc.utils import load_seed_splits, validate_seed

TRAIN_SPLIT = "train"
ID_COLUMNS = ("controller", "training_seed", "split", "episode_seed", "wind_level")
RECORD_COLUMNS = (*ID_COLUMNS, *METRIC_COLUMNS)
RECORDED_DIAGNOSTICS = ("solve_time", "fallback_used", "scaled_residual", "residual", "clip_active")

_STRING_COLUMNS = ("controller", "split", "wind_level", "failure_category")
_FLOAT_COLUMNS = tuple(
    name for name in METRIC_COLUMNS if name not in ("success", "failure_category", "steps")
)
_DTYPES: dict[str, Any] = {
    **dict.fromkeys(_STRING_COLUMNS, str),
    **dict.fromkeys(_FLOAT_COLUMNS, "float64"),
    "training_seed": "Int64",
    "episode_seed": "int64",
    "success": "bool",
    "steps": "int64",
}

ControllerFactory = Callable[[], Controller]


def _splits_path(config_dir: str | os.PathLike[str] | None) -> Path:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    return root / "env" / "splits.yaml"


def split_seeds(
    split: str, n: int | None = None, config_dir: str | os.PathLike[str] | None = None
) -> tuple[int, ...]:
    if split == TRAIN_SPLIT:
        raise ValueError(f"the {TRAIN_SPLIT!r} seed range is for training and cannot be evaluated")
    splits = load_seed_splits(_splits_path(config_dir))
    if split not in splits:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(splits)}")
    seeds = splits[split]
    if n is None:
        return tuple(seeds)
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an integer or None, got {type(n).__name__}")
    if not 1 <= n <= len(seeds):
        raise ValueError(f"n must lie in [1, {len(seeds)}] for split {split!r}, got {n}")
    return tuple(seeds[:n])


@dataclass(frozen=True)
class EvaluationSpec:
    controller: str
    split: str
    episode_seeds: tuple[int, ...]
    training_seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("controller", "split"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        if self.split == TRAIN_SPLIT:
            raise ValueError(f"split {TRAIN_SPLIT!r} is for training and cannot be evaluated")
        if isinstance(self.episode_seeds, str | bytes):
            raise TypeError("episode_seeds must be a sequence of integers")
        seeds = tuple(validate_seed(seed) for seed in self.episode_seeds)
        if not seeds:
            raise ValueError("episode_seeds must not be empty")
        if len(set(seeds)) != len(seeds):
            raise ValueError("episode_seeds must be unique")
        object.__setattr__(self, "episode_seeds", seeds)
        if self.training_seed is not None:
            object.__setattr__(self, "training_seed", validate_seed(self.training_seed))


@dataclass(frozen=True)
class EpisodeRecord:
    controller: str
    training_seed: int | None
    split: str
    episode_seed: int
    wind_level: str
    metrics: EpisodeMetrics

    def to_row(self) -> dict[str, Any]:
        return {
            "controller": self.controller,
            "training_seed": self.training_seed,
            "split": self.split,
            "episode_seed": self.episode_seed,
            "wind_level": self.wind_level,
            **self.metrics.to_mapping(),
        }


def _run_episode(
    env: DescentEnv, controller: Controller, spec: EvaluationSpec, seed: int
) -> EpisodeRecord:
    observation, info = env.reset(options={"episode_seed": seed, "split": spec.split})
    controller.reset(seed)
    wind_level = str(info["wind_level"])
    hover = np.array([env.scenario.vehicle.hover_throttle, 0.0])
    states: list[NDArray[np.float64]] = []
    commands: list[NDArray[np.float64]] = []
    violations: list[bool] = []
    durations: list[float] = []
    diagnostics: list[dict[str, Any]] = []
    touchdown = None
    done = False
    while not done:
        started = time.perf_counter()
        action, details = controller.act(observation)
        durations.append(time.perf_counter() - started)
        command = clip_action(action)
        observation, _, terminated, truncated, info = env.step(command)
        states.append(info["state"])
        commands.append(command)
        violations.append(bool(info["soft_constraint_violation"]))
        diagnostics.append({key: details[key] for key in RECORDED_DIAGNOSTICS if key in details})
        if info["touchdown_state"] is not None:
            touchdown = info["touchdown_state"]
        done = terminated or truncated
    trace = EpisodeTrace(
        outcome=info["outcome"],
        states=np.array(states),
        commands=np.array(commands),
        soft_violations=np.array(violations),
        step_times=np.array(durations),
        terminal_state=info["terminal_state"],
        touchdown_state=touchdown,
        hover=hover,
        dt=env.config.timing.dt,
        diagnostics=tuple(diagnostics),
    )
    return EpisodeRecord(
        controller=spec.controller,
        training_seed=spec.training_seed,
        split=spec.split,
        episode_seed=seed,
        wind_level=wind_level,
        metrics=compute_metrics(trace, env.config.reference),
    )


def evaluate(
    controller_factory: ControllerFactory,
    spec: EvaluationSpec,
    config_dir: str | os.PathLike[str] | None = None,
) -> list[EpisodeRecord]:
    if not isinstance(spec, EvaluationSpec):
        raise TypeError(f"spec must be EvaluationSpec, got {type(spec).__name__}")
    train_range = load_seed_splits(_splits_path(config_dir)).get(TRAIN_SPLIT)
    if train_range is not None and any(seed in train_range for seed in spec.episode_seeds):
        raise ValueError(f"episode seeds overlap the {TRAIN_SPLIT!r} range and cannot be evaluated")
    controller = controller_factory()
    if not isinstance(controller, Controller):
        raise TypeError(f"controller_factory must return a Controller, got {type(controller)}")
    env = make_env(spec.split, config_dir)
    return [_run_episode(env, controller, spec, seed) for seed in spec.episode_seeds]


def records_to_frame(records: Iterable[EpisodeRecord]) -> pd.DataFrame:
    rows = [record.to_row() for record in records]
    return pd.DataFrame(rows, columns=list(RECORD_COLUMNS)).astype(_DTYPES)


def _check_columns(frame: pd.DataFrame, where: str) -> None:
    if tuple(frame.columns) != RECORD_COLUMNS:
        raise ValueError(
            f"{where}: columns must be {list(RECORD_COLUMNS)}, got {list(frame.columns)}"
        )


def write_records(frame: pd.DataFrame, path: str | os.PathLike[str]) -> Path:
    _check_columns(frame, "frame")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target


def read_records(path: str | os.PathLike[str]) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        dtype=_DTYPES,
        encoding="utf-8",
        keep_default_na=False,
        na_values=[""],
        engine="python",
    )
    _check_columns(frame, os.fspath(path))
    return frame


def paired_columns(
    first: pd.DataFrame, second: pd.DataFrame, column: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if column not in RECORD_COLUMNS:
        raise ValueError(f"unknown column {column!r}")
    ordered = []
    for name, frame in (("first", first), ("second", second)):
        _check_columns(frame, name)
        if frame["episode_seed"].duplicated().any():
            raise ValueError(f"{name} frame repeats episode seeds; select one controller and seed")
        ordered.append(frame.sort_values("episode_seed"))
    left, right = ordered
    if (
        not left["episode_seed"]
        .reset_index(drop=True)
        .equals(right["episode_seed"].reset_index(drop=True))
    ):
        raise ValueError("frames do not cover the same episode seeds")
    return (
        left[column].to_numpy(dtype=np.float64),
        right[column].to_numpy(dtype=np.float64),
    )
