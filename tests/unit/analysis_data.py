from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aero_rlmpc.evaluation.learning import CURVE_COLUMNS
from aero_rlmpc.evaluation.manifest import STATUS_COMPLETED, finish, new_manifest, write_manifest
from aero_rlmpc.evaluation.runner import RECORD_COLUMNS, write_records
from aero_rlmpc.experiments.layout import (
    episodes_path,
    evaluation_dir_for,
    meta_path,
    run_dir_for,
    write_json,
)

SPLIT_START = {
    "validation": 50_000,
    "id_test": 100_000,
    "ood_wind": 200_000,
    "ood_atmos": 300_000,
    "ood_combined": 400_000,
    "calm_nominal": 500_000,
}
LEARNED = ("ppo", "hybrid")


def synthetic_frame(
    controller: str,
    training_seed: int | None,
    split: str,
    episodes: int,
    *,
    success: float = 0.8,
    violation: float = 0.3,
    spread: float = 1.0,
    offset: float = 0.0,
) -> pd.DataFrame:
    key = sum(ord(letter) for letter in controller) + 17 * (training_seed or 0) + len(split)
    rng = np.random.default_rng(key)
    ok = rng.random(episodes) < success
    touched = ok | (rng.random(episodes) < 0.5)
    nan = np.full(episodes, math.nan)

    def landing(scale: float) -> np.ndarray:
        return np.where(touched, spread * scale * rng.random(episodes) + offset, nan)

    residual = controller == "hybrid"
    frame = pd.DataFrame(
        {
            "controller": controller,
            "training_seed": training_seed,
            "split": split,
            "episode_seed": [SPLIT_START[split] + index for index in range(episodes)],
            "wind_level": "light",
            "success": ok,
            "failure_category": np.where(
                ok, "none", np.where(touched, "hard_touchdown", "timeout")
            ),
            "terminal_miss": spread * rng.random(episodes) + offset,
            "terminal_speed": spread * rng.random(episodes) + offset,
            "touchdown_miss": landing(0.1),
            "touchdown_speed": landing(0.2),
            "touchdown_vx": landing(0.05),
            "touchdown_vz": -landing(0.1),
            "touchdown_abs_theta": landing(0.1),
            "touchdown_abs_omega": landing(0.1),
            "rms_position_error": spread * rng.random(episodes) + offset,
            "rms_velocity_error": spread * rng.random(episodes) + offset,
            "control_effort": spread * rng.random(episodes) + offset,
            "control_smoothness": spread * rng.random(episodes) + offset,
            "soft_violation_fraction": np.where(rng.random(episodes) < violation, 0.1, 0.0),
            "residual_mean_throttle": rng.random(episodes) if residual else nan,
            "residual_mean_torque": rng.random(episodes) if residual else nan,
            "residual_bound_fraction": rng.random(episodes) if residual else nan,
            "residual_clip_fraction": rng.random(episodes) if residual else nan,
            "step_time_mean": 1e-3 * (1 + rng.random(episodes)),
            "step_time_p95": 2e-3 * (1 + rng.random(episodes)),
            "solve_time_mean": 5e-3 * rng.random(episodes)
            if controller in ("mpc", "hybrid")
            else nan,
            "solve_time_p95": 8e-3 * rng.random(episodes)
            if controller in ("mpc", "hybrid")
            else nan,
            "fallback_count": rng.integers(0, 3, episodes).astype(float)
            if controller in ("mpc", "hybrid")
            else nan,
            "steps": rng.integers(100, 300, episodes),
            "duration": 10.0,
        },
        columns=list(RECORD_COLUMNS),
    )
    return frame


def write_evaluation(
    root: Path,
    condition: str,
    frame: pd.DataFrame,
    wall: float = 1.5,
) -> None:
    controller = frame["controller"].iloc[0]
    seed = None if frame["training_seed"].isna().all() else int(frame["training_seed"].iloc[0])
    split = frame["split"].iloc[0]
    path = write_records(
        frame, episodes_path(evaluation_dir_for(root, condition), controller, seed, split)
    )
    write_json(
        meta_path(path),
        {
            "status": "completed",
            "condition": condition,
            "controller": controller,
            "training_seed": seed,
            "split": split,
            "n_episodes": len(frame),
            "wall_seconds": wall,
        },
    )


def write_run(
    root: Path,
    condition: str,
    controller: str,
    seed: int,
    curve: Sequence[float],
    *,
    status: str = STATUS_COMPLETED,
    steps: int = 1000,
    resumes: int = 0,
    episodes: int = 5,
    ended: bool = True,
) -> Path:
    run_dir = run_dir_for(root, condition, controller, seed)
    manifest = new_manifest(controller, seed, {"a": 1}, steps, "cpu")
    if ended:
        manifest = finish(manifest, status, steps if status == STATUS_COMPLETED else steps // 2)
    write_manifest(run_dir, dataclasses.replace(manifest, resumes=resumes))
    grid = [round(index * steps / max(len(curve) - 1, 1)) for index in range(len(curve))]
    table = pd.DataFrame(
        {
            "timesteps": grid,
            "episodes": episodes,
            "success_rate": list(curve),
            "mean_return": 0.0,
            "mean_episode_length": 100.0,
            "seed_first": 50_000,
            "seed_last": 50_004,
        },
        columns=list(CURVE_COLUMNS),
    )
    table.to_csv(run_dir / "learning_curve.csv", index=False, encoding="utf-8")
    return run_dir


def populate(
    root: Path,
    condition: str,
    splits: Mapping[str, int],
    *,
    controllers: Sequence[str] = ("baseline", "mpc", "ppo", "hybrid"),
    seeds: Sequence[int] = (0, 1, 2, 3),
    quality: Mapping[str, Mapping[str, Any]] | None = None,
    curves: bool = True,
) -> None:
    settings = quality or {}
    for controller in controllers:
        options = settings.get(controller, {})
        for split, episodes in splits.items():
            if controller in LEARNED:
                for seed in seeds:
                    frame = synthetic_frame(controller, seed, split, episodes, **options)
                    write_evaluation(root, condition, frame)
            else:
                write_evaluation(
                    root, condition, synthetic_frame(controller, None, split, episodes, **options)
                )
        if controller in LEARNED and curves:
            for seed in seeds:
                shift = 0.1 * seed + (0.1 if controller == "hybrid" else 0.0)
                write_run(
                    root,
                    condition,
                    controller,
                    seed,
                    [0.0, 0.3 + shift / 2, min(0.95, 0.6 + shift)],
                )
