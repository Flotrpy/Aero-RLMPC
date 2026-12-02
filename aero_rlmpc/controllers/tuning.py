from __future__ import annotations

import csv
import dataclasses
import itertools
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import yaml

from aero_rlmpc.controllers.baseline import BaselineController, BaselineGains
from aero_rlmpc.dynamics import VX, VZ, VehicleParams, load_vehicle_params
from aero_rlmpc.envs import DescentEnv, make_env
from aero_rlmpc.evaluation.rollout import run_episodes
from aero_rlmpc.utils import ConfigError, load_seed_splits

TUNING_SPLIT = "calm_nominal"
TUNING_SEED_SPLIT = "validation"
SPEED_DIGITS = 3
SELECTION_RULE = (
    "highest success rate; ties broken by lower mean touchdown speed among successes "
    f"(compared to {SPEED_DIGITS} decimals), then lower mean control effort"
)
YAML_HEADER = (
    "# Provisional normalized toy gains; tuned in simulation only. "
    "See docs/SPECIFICATION.md §6.1.\n"
)

GRIDS: Mapping[str, Mapping[str, tuple[float, ...]]] = MappingProxyType(
    {
        "coarse": MappingProxyType(
            {
                "kp_x": (0.15, 0.25, 0.35),
                "kd_x": (0.6, 0.9),
                "kp_v": (1.0, 1.5, 2.0),
                "ki_v": (0.1, 0.25),
            }
        ),
        "smoke": MappingProxyType({"kp_x": (0.3, 0.4), "ki_v": (0.25, 0.5)}),
    }
)

_GAIN_NAMES = tuple(item.name for item in dataclasses.fields(BaselineGains))
_CSV_COLUMNS = (
    "rank",
    *_GAIN_NAMES,
    "n_episodes",
    "n_success",
    "success_rate",
    "mean_touchdown_speed",
    "mean_control_effort",
)


@dataclass(frozen=True)
class TuningResult:
    gains: BaselineGains
    n_episodes: int
    n_success: int
    mean_touchdown_speed: float
    mean_control_effort: float

    def __post_init__(self) -> None:
        if not isinstance(self.gains, BaselineGains):
            raise TypeError(f"gains must be BaselineGains, got {type(self.gains).__name__}")
        if self.n_episodes < 1:
            raise ValueError(f"n_episodes must be positive, got {self.n_episodes}")
        if not 0 <= self.n_success <= self.n_episodes:
            raise ValueError(
                f"n_success must lie in [0, n_episodes], got {self.n_success} of {self.n_episodes}"
            )

    @property
    def success_rate(self) -> float:
        return self.n_success / self.n_episodes

    @property
    def rank_key(self) -> tuple[float, float, float]:
        speed = (
            math.inf
            if math.isnan(self.mean_touchdown_speed)
            else round(self.mean_touchdown_speed, SPEED_DIGITS)
        )
        return (-self.success_rate, speed, self.mean_control_effort)


def expand_grid(
    axes: Mapping[str, Sequence[float]], base: BaselineGains | None = None
) -> list[BaselineGains]:
    unknown = sorted(set(axes) - set(_GAIN_NAMES))
    if unknown:
        raise ValueError(f"unknown gain names {unknown}; expected a subset of {_GAIN_NAMES}")
    empty = sorted(name for name, values in axes.items() if len(values) == 0)
    if empty:
        raise ValueError(f"grid axes {empty} must not be empty")
    base = BaselineGains() if base is None else base
    names = list(axes)
    return [
        dataclasses.replace(base, **dict(zip(names, combination, strict=True)))
        for combination in itertools.product(*(axes[name] for name in names))
    ]


def evaluate_gains(
    env: DescentEnv,
    vehicle: VehicleParams,
    gains: BaselineGains,
    seeds: Sequence[int],
    split: str | None = None,
) -> TuningResult:
    if len(seeds) == 0:
        raise ValueError("seeds must not be empty")
    controller = BaselineController.from_config(gains, env.config, vehicle)
    results = run_episodes(env, controller, seeds, split)
    speeds = [
        math.hypot(item.touchdown_state[VX], item.touchdown_state[VZ])
        for item in results
        if item.success and item.touchdown_state is not None
    ]
    return TuningResult(
        gains=gains,
        n_episodes=len(results),
        n_success=sum(item.success for item in results),
        mean_touchdown_speed=float(np.mean(speeds)) if speeds else math.nan,
        mean_control_effort=float(np.mean([item.control_effort for item in results])),
    )


def rank_results(results: Sequence[TuningResult]) -> list[TuningResult]:
    return sorted(results, key=lambda item: item.rank_key)


def select_best(results: Sequence[TuningResult]) -> TuningResult:
    if len(results) == 0:
        raise ValueError("results must not be empty")
    return rank_results(results)[0]


def grid_search(
    env: DescentEnv,
    vehicle: VehicleParams,
    axes: Mapping[str, Sequence[float]],
    seeds: Sequence[int],
    split: str | None = None,
    base: BaselineGains | None = None,
) -> list[TuningResult]:
    return rank_results(
        [evaluate_gains(env, vehicle, gains, seeds, split) for gains in expand_grid(axes, base)]
    )


def write_results_csv(path: str | os.PathLike[str], results: Sequence[TuningResult]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for rank, item in enumerate(rank_results(results), start=1):
            writer.writerow(
                {
                    "rank": rank,
                    **dataclasses.asdict(item.gains),
                    "n_episodes": item.n_episodes,
                    "n_success": item.n_success,
                    "success_rate": item.success_rate,
                    "mean_touchdown_speed": item.mean_touchdown_speed,
                    "mean_control_effort": item.mean_control_effort,
                }
            )


def write_gains_yaml(
    path: str | os.PathLike[str], gains: BaselineGains, provenance: Mapping[str, Any]
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    document = {"baseline": {"gains": dataclasses.asdict(gains), "provenance": dict(provenance)}}
    with open(target, "w", encoding="utf-8", newline="") as handle:
        handle.write(YAML_HEADER)
        yaml.safe_dump(document, handle, sort_keys=False, default_flow_style=False)


def run_tuning(
    config_dir: str | os.PathLike[str],
    episodes: int,
    output: str | os.PathLike[str],
    results_path: str | os.PathLike[str],
    grid: str = "coarse",
    today: str | None = None,
) -> tuple[TuningResult, list[TuningResult]]:
    if grid not in GRIDS:
        raise ValueError(f"unknown grid {grid!r}; expected one of {sorted(GRIDS)}")
    root = Path(config_dir)
    splits = load_seed_splits(root / "env" / "splits.yaml")
    if TUNING_SEED_SPLIT not in splits:
        raise ConfigError(f"splits.yaml has no {TUNING_SEED_SPLIT!r} seed split")
    pool = splits[TUNING_SEED_SPLIT]
    if not 1 <= episodes <= len(pool):
        raise ValueError(f"episodes must lie in [1, {len(pool)}], got {episodes}")
    seeds = list(pool[:episodes])
    axes = GRIDS[grid]
    results = grid_search(
        make_env(TUNING_SPLIT, root),
        load_vehicle_params(root / "env" / "vehicle.yaml"),
        axes,
        seeds,
    )
    best = results[0]
    provenance = {
        "method": "grid_search",
        "grid": {name: list(values) for name, values in axes.items()},
        "n_grid_points": len(results),
        "conditions_split": TUNING_SPLIT,
        "seed_split": TUNING_SEED_SPLIT,
        "seed_first": seeds[0],
        "seed_last": seeds[-1],
        "n_episodes": episodes,
        "selection_rule": SELECTION_RULE,
        "selected_score": {
            "success_rate": best.success_rate,
            "mean_touchdown_speed": best.mean_touchdown_speed,
            "mean_control_effort": best.mean_control_effort,
        },
        "date": date.today().isoformat() if today is None else today,
    }
    write_results_csv(results_path, results)
    write_gains_yaml(output, best.gains, provenance)
    return best, results
