from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd

from aero_rlmpc.experiments.analysis import (
    COMPARISON_COLUMNS,
    COMPUTE_COLUMNS,
    CURVE_TABLE_COLUMNS,
    DESCRIPTIVE_COLUMNS,
    EFFECT_COLUMNS,
    EFFICIENCY_COLUMNS,
    FAILURE_COLUMNS,
    HYPOTHESIS_COLUMNS,
    PER_SEED_COLUMNS,
    SELECTION_COLUMNS,
    SUCCESS_COLUMNS,
    SWEEP_COLUMNS,
    THRESHOLD_COLUMNS,
)
from aero_rlmpc.experiments.config import NOMINAL_CONDITION
from aero_rlmpc.utils import ConfigError, validate_seed
from aero_rlmpc.visualization.style import SPLIT_ORDER, ordered_controllers, ordered_splits

NO_RESULTS_MESSAGE = "No experiment results yet — see docs/RUNNING_EXPERIMENTS.md."
ENVIRONMENT_FILE = "environment.json"
REPORT_FILE = "report.md"
TABLE_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "success_rates": SUCCESS_COLUMNS,
        "failure_categories": FAILURE_COLUMNS,
        "descriptive": DESCRIPTIVE_COLUMNS,
        "comparisons": COMPARISON_COLUMNS,
        "per_seed_tests": PER_SEED_COLUMNS,
        "learning_efficiency": EFFICIENCY_COLUMNS,
        "learning_curves": CURVE_TABLE_COLUMNS,
        "compute": COMPUTE_COLUMNS,
        "hypothesis_tests": HYPOTHESIS_COLUMNS,
        "pilot_selection": SELECTION_COLUMNS,
        "ablation_effects": EFFECT_COLUMNS,
        "sensitivity_sweeps": SWEEP_COLUMNS,
        "sensitivity_thresholds": THRESHOLD_COLUMNS,
    }
)
REQUIRED_TABLES = ("success_rates", "descriptive", "compute")
TRAJECTORY_PREFIXES: Mapping[str, str] = MappingProxyType(
    {"xz": "trajectory_xz", "series": "trajectory_series", "gif": "replay"}
)
TRAJECTORY_SUFFIXES: Mapping[str, str] = MappingProxyType(
    {"xz": "png", "series": "png", "gif": "gif"}
)
_TRAJECTORY_FILE = re.compile(
    r"(?P<prefix>trajectory_xz|trajectory_series|replay)_(?P<split>[A-Za-z0-9_]+)_seed(?P<seed>\d+)"
    r"\.(?P<suffix>png|gif)"
)
PAGE_FIGURES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "Controller comparison": ("success_rates",),
        "Touchdown errors": ("distributions_secondary",),
        "Tracking & effort": ("distributions_primary", "distributions_tracking", "compute_cost"),
        "Robustness": ("degradation", "sensitivity", "ablation_effects"),
        "Training": ("learning_curves",),
    }
)


def trajectory_stem(kind: str, split: str, episode_seed: int) -> str:
    if kind not in TRAJECTORY_PREFIXES:
        raise ValueError(f"kind must be one of {list(TRAJECTORY_PREFIXES)}, got {kind!r}")
    if not re.fullmatch(r"[A-Za-z0-9_]+", split):
        raise ValueError(f"split must be alphanumeric with underscores, got {split!r}")
    return f"{TRAJECTORY_PREFIXES[kind]}_{split}_seed{validate_seed(episode_seed)}"


@dataclass(frozen=True)
class TrajectoryFile:
    kind: str
    split: str
    episode_seed: int
    path: Path


def trajectory_files(figures_dir: str | os.PathLike[str]) -> tuple[TrajectoryFile, ...]:
    root = Path(figures_dir)
    if not root.is_dir():
        return ()
    found = []
    for path in sorted(root.iterdir()):
        match = _TRAJECTORY_FILE.fullmatch(path.name)
        if match is None:
            continue
        kind = next(key for key, prefix in TRAJECTORY_PREFIXES.items() if prefix == match["prefix"])
        if TRAJECTORY_SUFFIXES[kind] == match["suffix"]:
            found.append(TrajectoryFile(kind, match["split"], int(match["seed"]), path))
    return tuple(found)


def _split_rank(split: str) -> int:
    return SPLIT_ORDER.index(split) if split in SPLIT_ORDER else len(SPLIT_ORDER)


def trajectory_index(
    files: tuple[TrajectoryFile, ...],
) -> dict[tuple[str, int], dict[str, Path]]:
    index: dict[tuple[str, int], dict[str, Path]] = {}
    for item in files:
        index.setdefault((item.split, item.episode_seed), {})[item.kind] = item.path
    ordered = sorted(index, key=lambda key: (_split_rank(key[0]), key[0], key[1]))
    return {key: index[key] for key in ordered}


def read_table(path: str | os.PathLike[str], name: str) -> pd.DataFrame:
    if name not in TABLE_COLUMNS:
        raise ValueError(f"unknown table {name!r}; expected one of {list(TABLE_COLUMNS)}")
    try:
        frame = pd.read_csv(path, encoding="utf-8")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{os.fspath(path)}: cannot read the {name} table: {exc}") from exc
    if tuple(frame.columns) != TABLE_COLUMNS[name]:
        raise ConfigError(
            f"{os.fspath(path)}: columns must be {list(TABLE_COLUMNS[name])}, "
            f"got {list(frame.columns)}"
        )
    return frame


def _read_environment(path: Path) -> Mapping[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path}: cannot read the environment record: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f"{path}: the environment record must be a JSON object")
    return document


@dataclass(frozen=True, eq=False)
class ExperimentData:
    name: str
    directory: Path
    tables: Mapping[str, pd.DataFrame]
    environment: Mapping[str, Any] | None = None
    report: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tables", MappingProxyType(dict(self.tables)))

    def has(self, name: str) -> bool:
        return name in self.tables and not self.tables[name].empty

    @property
    def conditions(self) -> tuple[str, ...]:
        names = list(dict.fromkeys(self.tables["success_rates"]["condition"]))
        return tuple(sorted(names, key=lambda name: name != NOMINAL_CONDITION))

    @property
    def controllers(self) -> tuple[str, ...]:
        return tuple(ordered_controllers(self.tables["success_rates"]["controller"]))

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(ordered_splits(self.tables["success_rates"]["split"]))


def discover_experiments(summary_root: str | os.PathLike[str]) -> tuple[str, ...]:
    root = Path(summary_root)
    if not root.is_dir():
        return ()
    return tuple(
        entry.name
        for entry in sorted(root.iterdir())
        if entry.is_dir() and (entry / "success_rates.csv").is_file()
    )


def load_experiment(directory: str | os.PathLike[str]) -> ExperimentData:
    root = Path(directory)
    if not root.is_dir():
        raise ConfigError(f"summary directory not found: {root}")
    tables = {
        name: read_table(root / f"{name}.csv", name)
        for name in TABLE_COLUMNS
        if (root / f"{name}.csv").is_file()
    }
    missing = [name for name in REQUIRED_TABLES if name not in tables]
    if missing:
        raise ConfigError(f"{root}: missing summary tables {missing}")
    empty = [name for name in REQUIRED_TABLES if tables[name].empty]
    if empty:
        raise ConfigError(f"{root}: the summary tables {empty} have no rows")
    environment_path = root / ENVIRONMENT_FILE
    report_path = root / REPORT_FILE
    return ExperimentData(
        name=root.name,
        directory=root,
        tables=tables,
        environment=_read_environment(environment_path) if environment_path.is_file() else None,
        report=report_path.read_text(encoding="utf-8") if report_path.is_file() else None,
    )


def filter_condition(frame: pd.DataFrame, condition: str) -> pd.DataFrame:
    return frame[frame["condition"] == condition].reset_index(drop=True)


@dataclass(frozen=True)
class Overview:
    name: str
    conditions: tuple[str, ...]
    controllers: tuple[str, ...]
    splits: tuple[str, ...]
    n_training_seeds: Mapping[str, int]
    n_episodes: Mapping[str, int]
    training_runs: int
    training_steps: int
    incomplete_runs: int
    cpu_hours: float | None
    hardware: str | None
    git_commit: str | None
    git_dirty: bool | None
    packages: Mapping[str, str | None]


def _describe_hardware(hardware: object) -> str | None:
    if hardware is None:
        return None
    if isinstance(hardware, Mapping):
        return ", ".join(f"{key}: {value}" for key, value in hardware.items())
    return str(hardware)


def overview(data: ExperimentData) -> Overview:
    success = data.tables["success_rates"]
    compute = data.tables["compute"]
    training = compute[compute["kind"] == "training"]
    total = compute[compute["kind"] == "total"]
    seeds = success.groupby("controller")["n_training_seeds"].max()
    episodes = success.groupby("split")["n_episodes"].max()
    hours = float(total["cpu_hours"].iloc[0]) if len(total) else math.nan
    environment = data.environment or {}
    return Overview(
        name=data.name,
        conditions=data.conditions,
        controllers=data.controllers,
        splits=data.splits,
        n_training_seeds={name: int(seeds[name]) for name in data.controllers},
        n_episodes={name: int(episodes[name]) for name in data.splits},
        training_runs=len(training),
        training_steps=int(training["steps"].fillna(0).sum()),
        incomplete_runs=int((training["status"] != "completed").sum()),
        cpu_hours=None if math.isnan(hours) else hours,
        hardware=_describe_hardware(environment.get("hardware")),
        git_commit=environment.get("git_commit"),
        git_dirty=environment.get("git_dirty"),
        packages=dict(environment.get("packages") or {}),
    )


SUCCESS_DISPLAY = (
    "controller",
    "split",
    "level",
    "training_seed",
    "n_training_seeds",
    "n_episodes",
    "successes",
    "rate",
    "wilson_low",
    "wilson_high",
)
FAILURE_DISPLAY = ("controller", "split", "category", "count", "fraction", "n_pooled_episodes")
METRIC_DISPLAY = (
    "controller",
    "split",
    "metric",
    "n_training_seeds",
    "n_episodes",
    "n_valid",
    "n_excluded",
    "mean",
    "sd",
    "median",
    "iqr",
)
TRAINING_DISPLAY = (
    "controller",
    "training_seed",
    "status",
    "n_training_seeds",
    "n_episodes",
    "final_step",
    "steps_to_threshold",
    "auc",
    "final_success",
)
STATISTICS_DISPLAY = (
    "test_id",
    "split",
    "metric",
    "procedure",
    "n_training_seeds",
    "n_training_seeds_second",
    "n_episodes",
    "estimate",
    "ci_low",
    "ci_high",
    "p_value",
    "holm_adjusted",
    "rejected",
    "status",
)


def _display(
    data: ExperimentData, name: str, condition: str, columns: tuple[str, ...]
) -> pd.DataFrame:
    table = data.tables.get(name)
    if table is None:
        return pd.DataFrame(columns=list(columns))
    return filter_condition(table, condition)[list(columns)]


def success_rows(data: ExperimentData, condition: str) -> pd.DataFrame:
    return _display(data, "success_rates", condition, SUCCESS_DISPLAY)


def failure_rows(data: ExperimentData, condition: str) -> pd.DataFrame:
    return _display(data, "failure_categories", condition, FAILURE_DISPLAY)


def training_rows(data: ExperimentData, condition: str) -> pd.DataFrame:
    return _display(data, "learning_efficiency", condition, TRAINING_DISPLAY)


def metric_rows(data: ExperimentData, condition: str, tiers: tuple[str, ...]) -> pd.DataFrame:
    rows = filter_condition(data.tables["descriptive"], condition)
    return rows[rows["tier"].isin(tiers)][list(METRIC_DISPLAY)].reset_index(drop=True)


def comparison_rows(data: ExperimentData, condition: str, role: str = "primary") -> pd.DataFrame:
    table = data.tables.get("comparisons")
    if table is None:
        return pd.DataFrame(columns=list(TABLE_COLUMNS["comparisons"]))
    rows = filter_condition(table, condition)
    return rows[rows["role"] == role].reset_index(drop=True)


def statistics_rows(data: ExperimentData) -> pd.DataFrame | None:
    if not data.has("hypothesis_tests"):
        return None
    return data.tables["hypothesis_tests"][list(STATISTICS_DISPLAY)]
