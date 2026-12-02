from __future__ import annotations

import json
import os
import platform
import time
from collections import Counter
from datetime import date
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from aero_rlmpc.controllers.mpc import load_mpc_controller
from aero_rlmpc.envs import default_config_dir, make_env
from aero_rlmpc.utils import ConfigError, load_seed_splits

BENCHMARK_SPLIT = "calm_nominal"
BENCHMARK_SEED_SPLIT = "validation"
_PACKAGES = ("numpy", "scipy", "cvxpy", "clarabel", "gymnasium")


def platform_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {name: metadata.version(name) for name in _PACKAGES},
    }


def timing_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def run_mpc_benchmark(
    config_dir: str | os.PathLike[str] | None = None,
    episodes: int = 5,
    split: str = BENCHMARK_SPLIT,
    seed_split: str = BENCHMARK_SEED_SPLIT,
    today: str | None = None,
) -> dict[str, Any]:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    pools = load_seed_splits(root / "env" / "splits.yaml")
    if seed_split not in pools:
        raise ConfigError(f"splits.yaml has no {seed_split!r} seed split")
    pool = pools[seed_split]
    if not 1 <= episodes <= len(pool):
        raise ValueError(f"episodes must lie in [1, {len(pool)}], got {episodes}")
    seeds = list(pool[:episodes])
    env = make_env(split, root)
    controller = load_mpc_controller(root)
    solve_times: list[float] = []
    fallbacks: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    started = time.perf_counter()
    for seed in seeds:
        observation, _ = env.reset(options={"episode_seed": seed})
        controller.reset(seed)
        done = False
        while not done:
            action, info = controller.act(observation)
            solve_times.append(info["solve_time"])
            fallbacks[info["fallback"]] += 1
            statuses[info["status"]] += 1
            observation, _, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
        outcomes[step_info["outcome"]] += 1
    wall = time.perf_counter() - started
    steps = len(solve_times)
    return {
        "controller": "mpc_inspired_c2",
        "date": date.today().isoformat() if today is None else today,
        "conditions_split": split,
        "seed_split": seed_split,
        "seed_first": seeds[0],
        "seed_last": seeds[-1],
        "episodes": episodes,
        "steps": steps,
        "horizon": controller.config.horizon,
        "solver": "CLARABEL",
        "outcomes": dict(sorted(outcomes.items())),
        "solve_time_seconds": timing_summary(solve_times),
        "fallback_counts": dict(sorted(fallbacks.items())),
        "status_counts": dict(sorted(statuses.items())),
        "wall_time_seconds": wall,
        "env_steps_per_second": steps / wall,
        "platform": platform_info(),
    }


def write_benchmark(path: str | os.PathLike[str], result: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
