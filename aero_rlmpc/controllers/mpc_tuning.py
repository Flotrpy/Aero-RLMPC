from __future__ import annotations

import csv
import dataclasses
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

from aero_rlmpc.controllers.baseline import BaselineGains, load_baseline_gains
from aero_rlmpc.controllers.mpc import MPCController
from aero_rlmpc.controllers.mpc_config import MPCConfig, mpc_config_to_mapping
from aero_rlmpc.controllers.tuning import SPEED_DIGITS, TUNING_SEED_SPLIT, TUNING_SPLIT
from aero_rlmpc.dynamics import VX, VZ
from aero_rlmpc.envs import DescentEnv, make_env
from aero_rlmpc.evaluation.rollout import run_episodes
from aero_rlmpc.utils import ConfigError, load_seed_splits

SELECTION_RULE = (
    "highest success rate; ties broken by lower mean touchdown speed among successes "
    f"(compared to {SPEED_DIGITS} decimals), then lower mean control effort"
)
YAML_HEADER = (
    "# Provisional normalized toy weights; tuned in simulation only. "
    "See docs/SPECIFICATION.md §5.5.\n"
)

CANDIDATES: Mapping[str, Mapping[str, Mapping[str, Any]]] = MappingProxyType(
    {
        "sanity": MappingProxyType(
            {
                "initial": MappingProxyType({}),
                "lateral_soft": MappingProxyType({"q": (2.0, 1.0, 2.0, 4.0, 4.0, 0.2)}),
                "lateral_stiff": MappingProxyType({"q": (8.0, 1.0, 2.0, 4.0, 4.0, 0.2)}),
                "descent_soft": MappingProxyType({"q": (4.0, 1.0, 2.0, 2.0, 4.0, 0.2)}),
                "descent_stiff": MappingProxyType({"q": (4.0, 1.0, 2.0, 8.0, 4.0, 0.2)}),
                "attitude_stiff": MappingProxyType({"q": (4.0, 1.0, 2.0, 4.0, 16.0, 1.0)}),
                "effort_heavy": MappingProxyType(
                    {"r": (0.5, 0.5), "r_delta": (1.0, 1.0)},
                ),
                "effort_light": MappingProxyType(
                    {"r": (0.02, 0.02), "r_delta": (0.05, 0.05)},
                ),
                "spec_floor": MappingProxyType({"altitude_floor": 0.0}),
            }
        ),
        "smoke": MappingProxyType(
            {
                "short": MappingProxyType({"horizon": 6}),
                "short_stiff": MappingProxyType(
                    {"horizon": 6, "q": (8.0, 1.0, 2.0, 4.0, 4.0, 0.2)}
                ),
            }
        ),
    }
)

_CSV_COLUMNS = (
    "rank",
    "name",
    "horizon",
    "q_x",
    "q_z",
    "q_vx",
    "q_vz",
    "q_theta",
    "q_omega",
    "r_throttle",
    "r_torque",
    "r_delta_throttle",
    "r_delta_torque",
    "slack_weight",
    "altitude_floor",
    "n_episodes",
    "n_success",
    "success_rate",
    "mean_touchdown_speed",
    "mean_control_effort",
)


@dataclass(frozen=True)
class MPCTuningResult:
    name: str
    config: MPCConfig
    n_episodes: int
    n_success: int
    mean_touchdown_speed: float
    mean_control_effort: float

    def __post_init__(self) -> None:
        if not isinstance(self.config, MPCConfig):
            raise TypeError(f"config must be MPCConfig, got {type(self.config).__name__}")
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


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    return value


def candidate_configs(
    overrides: Mapping[str, Mapping[str, Any]], base: MPCConfig | None = None
) -> dict[str, MPCConfig]:
    base = MPCConfig() if base is None else base
    return {name: dataclasses.replace(base, **dict(values)) for name, values in overrides.items()}


def evaluate_candidate(
    env: DescentEnv,
    gains: BaselineGains,
    name: str,
    config: MPCConfig,
    seeds: Sequence[int],
    split: str | None = None,
) -> MPCTuningResult:
    if len(seeds) == 0:
        raise ValueError("seeds must not be empty")
    controller = MPCController.from_config(config, env.config, gains)
    results = run_episodes(env, controller, seeds, split)
    speeds = [
        math.hypot(item.touchdown_state[VX], item.touchdown_state[VZ])
        for item in results
        if item.success and item.touchdown_state is not None
    ]
    return MPCTuningResult(
        name=name,
        config=config,
        n_episodes=len(results),
        n_success=sum(item.success for item in results),
        mean_touchdown_speed=float(np.mean(speeds)) if speeds else math.nan,
        mean_control_effort=float(np.mean([item.control_effort for item in results])),
    )


def rank_results(results: Sequence[MPCTuningResult]) -> list[MPCTuningResult]:
    return sorted(results, key=lambda item: item.rank_key)


def write_results_csv(path: str | os.PathLike[str], results: Sequence[MPCTuningResult]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for rank, item in enumerate(rank_results(results), start=1):
            config = item.config
            writer.writerow(
                {
                    "rank": rank,
                    "name": item.name,
                    "horizon": config.horizon,
                    **dict(zip(_CSV_COLUMNS[3:9], config.q, strict=True)),
                    **dict(zip(_CSV_COLUMNS[9:11], config.r, strict=True)),
                    **dict(zip(_CSV_COLUMNS[11:13], config.r_delta, strict=True)),
                    "slack_weight": config.slack_weight,
                    "altitude_floor": config.altitude_floor,
                    "n_episodes": item.n_episodes,
                    "n_success": item.n_success,
                    "success_rate": item.success_rate,
                    "mean_touchdown_speed": item.mean_touchdown_speed,
                    "mean_control_effort": item.mean_control_effort,
                }
            )


def write_mpc_yaml(path: str | os.PathLike[str], config: MPCConfig) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    document = {"mpc": mpc_config_to_mapping(config)}
    with open(target, "w", encoding="utf-8", newline="") as handle:
        handle.write(YAML_HEADER)
        yaml.safe_dump(document, handle, sort_keys=False, default_flow_style=None)


def run_mpc_tuning(
    config_dir: str | os.PathLike[str],
    episodes: int,
    output: str | os.PathLike[str],
    results_path: str | os.PathLike[str],
    candidates: str = "sanity",
    today: str | None = None,
) -> tuple[MPCTuningResult, list[MPCTuningResult]]:
    if candidates not in CANDIDATES:
        raise ValueError(f"unknown candidates {candidates!r}; expected one of {sorted(CANDIDATES)}")
    root = Path(config_dir)
    splits = load_seed_splits(root / "env" / "splits.yaml")
    if TUNING_SEED_SPLIT not in splits:
        raise ConfigError(f"splits.yaml has no {TUNING_SEED_SPLIT!r} seed split")
    pool = splits[TUNING_SEED_SPLIT]
    if not 1 <= episodes <= len(pool):
        raise ValueError(f"episodes must lie in [1, {len(pool)}], got {episodes}")
    seeds = list(pool[:episodes])
    overrides = CANDIDATES[candidates]
    env = make_env(TUNING_SPLIT, root)
    gains = load_baseline_gains(root / "controllers" / "baseline.yaml")
    results = rank_results(
        [
            evaluate_candidate(env, gains, name, config, seeds)
            for name, config in candidate_configs(overrides).items()
        ]
    )
    best = results[0]
    provenance = {
        "method": "candidate_comparison",
        "candidate_set": candidates,
        "candidates": {name: _plain(values) for name, values in overrides.items()},
        "n_candidates": len(results),
        "conditions_split": TUNING_SPLIT,
        "seed_split": TUNING_SEED_SPLIT,
        "seed_first": seeds[0],
        "seed_last": seeds[-1],
        "n_episodes": episodes,
        "selection_rule": SELECTION_RULE,
        "selected": best.name,
        "selected_score": {
            "success_rate": best.success_rate,
            "mean_touchdown_speed": best.mean_touchdown_speed,
            "mean_control_effort": best.mean_control_effort,
        },
        "date": date.today().isoformat() if today is None else today,
    }
    write_results_csv(results_path, results)
    write_mpc_yaml(output, dataclasses.replace(best.config, provenance=provenance))
    return best, results
