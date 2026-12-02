from __future__ import annotations

import math
import os
import time
from collections import Counter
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
from aero_rlmpc.dynamics import load_vehicle_params
from aero_rlmpc.envs import DescentEnv, default_config_dir, make_env
from aero_rlmpc.evaluation.manifest import cpu_info, package_versions
from aero_rlmpc.evaluation.rollout import run_episode
from aero_rlmpc.training.config import PPOTrainingConfig
from aero_rlmpc.training.envs import make_training_vec_env, validation_seeds
from aero_rlmpc.training.train import build_model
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


def measure_ppo_throughput(
    config: PPOTrainingConfig,
    config_dir: str | os.PathLike[str] | None = None,
    steps: int = 4096,
    training_seed: int = 0,
) -> dict[str, Any]:
    requested = _positive_int("steps", steps)
    threads = torch.get_num_threads()
    seed_everything(training_seed)
    torch.set_num_threads(config.torch_threads)
    env = make_training_vec_env(config, training_seed, config_dir=config_dir)
    try:
        model = build_model(config, env, training_seed)
        started = time.perf_counter()
        model.learn(total_timesteps=requested)
        wall = time.perf_counter() - started
        done = int(model.num_timesteps)
        device = str(model.device)
    finally:
        env.close()
        torch.set_num_threads(threads)
    return {
        "controller": "ppo_c3",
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


def runtime_estimates(
    c3_steps_per_second: float, c4_steps_per_second_bound: float, workers: int = 1
) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "steps": steps,
            "seeds": seeds,
            "workers": workers,
            "c3_hours": estimate_hours(steps, seeds, c3_steps_per_second, workers),
            "c4_hours_lower_bound": estimate_hours(
                steps, seeds, c4_steps_per_second_bound, workers
            ),
        }
        for name, steps, seeds in SCENARIOS
    ]


def run_throughput_benchmark(
    config: PPOTrainingConfig,
    config_dir: str | os.PathLike[str] | None = None,
    episodes: int = 5,
    train_steps: int = 4096,
    workers: int = 1,
    today: str | None = None,
) -> dict[str, Any]:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    c1 = measure_baseline_throughput(root, episodes)
    c2 = run_mpc_benchmark(root, episodes, today=today)
    c3 = measure_ppo_throughput(config, root, train_steps)
    return {
        "date": date.today().isoformat() if today is None else today,
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "estimates_note": (
            "Estimated hours = steps x seeds / (steps per second x workers) / 3600. C4 trains "
            "with the MPC in the loop, so the C2 closed-loop rate is an upper bound on its "
            "steps per second and the C4 hours are a lower bound."
        ),
        "estimates": runtime_estimates(
            c3["env_steps_per_second"], c2["env_steps_per_second"], workers
        ),
        "platform": {
            "cpu": cpu_info(),
            "packages": package_versions(),
            "torch_threads": config.torch_threads,
            "device": c3["device"],
        },
    }
