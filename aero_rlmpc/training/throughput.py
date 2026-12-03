from __future__ import annotations

import math
import os
import time
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import torch

from aero_rlmpc.controllers.base import Controller
from aero_rlmpc.controllers.baseline import BaselineController, load_baseline_gains
from aero_rlmpc.controllers.mpc_benchmark import (
    BENCHMARK_SPLIT,
    run_mpc_benchmark,
    write_benchmark,
)
from aero_rlmpc.controllers.residual import ResidualConfig, residual_config_to_mapping
from aero_rlmpc.dynamics import load_vehicle_params
from aero_rlmpc.envs import DescentEnv, default_config_dir, make_env
from aero_rlmpc.evaluation.manifest import cpu_info, package_versions
from aero_rlmpc.evaluation.rollout import run_episode
from aero_rlmpc.training.config import PPOTrainingConfig
from aero_rlmpc.training.envs import make_training_vec_env, validation_seeds
from aero_rlmpc.training.hybrid_config import HybridTrainingConfig
from aero_rlmpc.training.train import build_hybrid_model, build_model
from aero_rlmpc.utils.seeding import seed_everything

TARGET_STEPS = 1_000_000
TARGET_SEEDS = 10
FALLBACK_STEPS = 500_000
FALLBACK_SEEDS = 5
SCENARIOS = (
    ("target", TARGET_STEPS, TARGET_SEEDS),
    ("fallback_steps", FALLBACK_STEPS, TARGET_SEEDS),
    ("fallback_seeds", TARGET_STEPS, FALLBACK_SEEDS),
    ("fallback_both", FALLBACK_STEPS, FALLBACK_SEEDS),
)
SECONDS_PER_HOUR = 3600.0
DEFAULT_WORKERS = (1, 4)

write_throughput = write_benchmark


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def estimate_hours(
    steps: int, seeds: int, steps_per_second: float, workers: int = 1, conditions: int = 1
) -> float:
    count = _positive_int("steps", steps) * _positive_int("seeds", seeds)
    count *= _positive_int("conditions", conditions)
    parallel = _positive_int("workers", workers)
    if (
        isinstance(steps_per_second, bool)
        or not isinstance(steps_per_second, int | float)
        or not math.isfinite(steps_per_second)
        or steps_per_second <= 0.0
    ):
        raise ValueError(f"steps_per_second must be positive and finite, got {steps_per_second!r}")
    return count / (steps_per_second * parallel) / SECONDS_PER_HOUR


def measure_rollout_throughput(
    env: DescentEnv, controller: Controller, seeds: tuple[int, ...]
) -> dict[str, Any]:
    outcomes: Counter[str] = Counter()
    steps = 0
    started = time.perf_counter()
    for seed in seeds:
        result = run_episode(env, controller, seed)
        steps += result.steps
        outcomes[result.outcome] += 1
    wall = time.perf_counter() - started
    return {
        "episodes": len(seeds),
        "steps": steps,
        "outcomes": dict(sorted(outcomes.items())),
        "wall_time_seconds": wall,
        "env_steps_per_second": steps / wall,
    }


def measure_baseline_throughput(
    config_dir: str | os.PathLike[str] | None = None,
    episodes: int = 5,
    split: str = BENCHMARK_SPLIT,
) -> dict[str, Any]:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    seeds = validation_seeds(episodes, root)
    env = make_env(split, root)
    controller = BaselineController.from_config(
        load_baseline_gains(root / "controllers" / "baseline.yaml"),
        env.config,
        load_vehicle_params(root / "env" / "vehicle.yaml"),
    )
    return {
        "controller": "baseline_c1",
        "conditions_split": split,
        "seed_first": seeds[0],
        "seed_last": seeds[-1],
        **measure_rollout_throughput(env, controller, seeds),
    }


def _measure_training(
    config: PPOTrainingConfig,
    hybrid: HybridTrainingConfig | None,
    config_dir: str | os.PathLike[str] | None,
    steps: int,
    training_seed: int,
) -> dict[str, Any]:
    requested = _positive_int("steps", steps)
    threads = torch.get_num_threads()
    seed_everything(training_seed)
    torch.set_num_threads(config.torch_threads)
    residual = None if hybrid is None else hybrid.residual
    env = make_training_vec_env(config, training_seed, config_dir=config_dir, residual=residual)
    try:
        model = (
            build_model(config, env, training_seed)
            if hybrid is None
            else build_hybrid_model(hybrid, env, training_seed)
        )
        started = time.perf_counter()
        model.learn(total_timesteps=requested)
        wall = time.perf_counter() - started
        done = int(model.num_timesteps)
        device = str(model.device)
    finally:
        env.close()
        torch.set_num_threads(threads)
    return {
        "controller": "ppo_c3" if hybrid is None else "hybrid_c4",
        "conditions_split": config.train_split,
        "requested_steps": requested,
        "steps": done,
        "n_envs": config.n_envs,
        "vec_env": config.vec_env,
        "n_steps": config.n_steps,
        "batch_size": config.batch_size,
        "n_epochs": config.n_epochs,
        "torch_threads": config.torch_threads,
        "device": device,
        "wall_time_seconds": wall,
        "env_steps_per_second": done / wall,
    }


def measure_ppo_throughput(
    config: PPOTrainingConfig,
    config_dir: str | os.PathLike[str] | None = None,
    steps: int = 4096,
    training_seed: int = 0,
) -> dict[str, Any]:
    return _measure_training(config, None, config_dir, steps, training_seed)


def measure_hybrid_throughput(
    config: HybridTrainingConfig,
    config_dir: str | os.PathLike[str] | None = None,
    steps: int = 2048,
    training_seed: int = 0,
) -> dict[str, Any]:
    result = _measure_training(config.ppo, config, config_dir, steps, training_seed)
    return {**result, "residual": residual_config_to_mapping(config.residual)}


def runtime_estimates(
    c3_steps_per_second: float, c4_steps_per_second: float, workers: int = 1
) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "steps": steps,
            "seeds": seeds,
            "workers": workers,
            "c3_hours": estimate_hours(steps, seeds, c3_steps_per_second, workers),
            "c4_hours": estimate_hours(steps, seeds, c4_steps_per_second, workers),
        }
        for name, steps, seeds in SCENARIOS
    ]


def run_throughput_benchmark(
    config: PPOTrainingConfig,
    config_dir: str | os.PathLike[str] | None = None,
    episodes: int = 5,
    train_steps: int = 4096,
    workers: Sequence[int] = DEFAULT_WORKERS,
    today: str | None = None,
    hybrid_config: HybridTrainingConfig | None = None,
    hybrid_steps: int = 2048,
) -> dict[str, Any]:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    counts = tuple(_positive_int("workers", count) for count in workers)
    if not counts:
        raise ValueError("workers must name at least one worker count")
    _positive_int("train_steps", train_steps)
    _positive_int("hybrid_steps", hybrid_steps)
    hybrid = (
        HybridTrainingConfig(config, ResidualConfig()) if hybrid_config is None else hybrid_config
    )
    c1 = measure_baseline_throughput(root, episodes)
    c2 = run_mpc_benchmark(root, episodes, today=today)
    c3 = measure_ppo_throughput(config, root, train_steps)
    c4 = measure_hybrid_throughput(hybrid, root, hybrid_steps)
    return {
        "date": date.today().isoformat() if today is None else today,
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "c4": c4,
        "estimates_note": (
            "Estimated hours = steps x seeds / (steps per second x workers) / 3600 using the "
            "measured C3 and C4 training rates. C4 trains with the MPC in the loop. Multi-worker "
            "columns assume linear scaling across independent runs and are not measured."
        ),
        "estimates": [
            row
            for count in counts
            for row in runtime_estimates(
                c3["env_steps_per_second"], c4["env_steps_per_second"], count
            )
        ],
        "platform": {
            "cpu": cpu_info(),
            "packages": package_versions(),
            "torch_threads": config.torch_threads,
            "device": c3["device"],
        },
    }
