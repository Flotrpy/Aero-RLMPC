from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from aero_rlmpc.evaluation.statistics import CONFIDENCE, N_BOOTSTRAP, Seed
from aero_rlmpc.utils.config import ConfigError

CURVE_COLUMNS = (
    "timesteps",
    "episodes",
    "success_rate",
    "mean_return",
    "mean_episode_length",
    "seed_first",
    "seed_last",
)
SUMMARY_COLUMNS = (
    "training_seed",
    "n_evaluations",
    "final_step",
    "final_success",
    "peak_success",
    "steps_to_threshold",
    "reached_threshold",
    "auc",
)
CURVE_VALUES = ("success_rate", "mean_return", "mean_episode_length")
AGGREGATE_COLUMNS = ("timesteps", "n_seeds", "mean", "sd", "ci_low", "ci_high")
_REPLICATE_BLOCK = 1000


def read_learning_curve(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read a run's ``learning_curve.csv`` sorted by step, one row per evaluation step.

    A run that was interrupted after a checkpoint and then resumed re-evaluates the steps
    following that checkpoint, so a step can appear twice; the last record of each step is
    kept.
    """
    try:
        frame = pd.read_csv(path, encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError(f"learning curve not found: {os.fspath(path)}") from exc
    if tuple(frame.columns) != CURVE_COLUMNS:
        raise ConfigError(
            f"{os.fspath(path)}: columns must be {list(CURVE_COLUMNS)}, got {list(frame.columns)}"
        )
    if frame.empty:
        raise ConfigError(f"{os.fspath(path)}: the learning curve has no evaluations")
    frame = frame.drop_duplicates("timesteps", keep="last").sort_values("timesteps")
    return frame.reset_index(drop=True)


def _curve(
    timesteps: ArrayLike, values: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    steps = np.asarray(timesteps, dtype=np.float64)
    scores = np.asarray(values, dtype=np.float64)
    if steps.ndim != 1 or steps.size == 0:
        raise ValueError("timesteps must be a non-empty one-dimensional array")
    if scores.shape != steps.shape:
        raise ValueError(f"values must match timesteps, got {scores.shape} and {steps.shape}")
    if not (np.all(np.isfinite(steps)) and np.all(np.isfinite(scores))):
        raise ValueError("timesteps and values must be finite")
    if np.any(np.diff(steps) <= 0.0):
        raise ValueError("timesteps must be strictly increasing")
    return steps, scores


def steps_to_threshold(
    timesteps: ArrayLike, success_rate: ArrayLike, threshold: float
) -> int | None:
    """First evaluation step whose validation success rate reaches ``threshold``.

    The result is resolved only to the evaluation grid (``eval_freq``). It is ``None`` when the
    curve never reaches the threshold, so the run is right-censored at its final step; callers
    must not treat ``None`` as a measured number of steps.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, int | float):
        raise TypeError(f"threshold must be a number, got {type(threshold).__name__}")
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must lie in (0, 1], got {threshold}")
    steps, scores = _curve(timesteps, success_rate)
    reached = np.flatnonzero(scores >= threshold)
    return None if reached.size == 0 else int(steps[reached[0]])


def learning_curve_auc(timesteps: ArrayLike, values: ArrayLike) -> float:
    """Trapezoidal area under the curve over the steps, divided by the step range.

    The result is the time-averaged value of the piecewise-linear curve between the first and
    last evaluation step, so it lies in the range of the values (in [0, 1] for a success
    rate) and is comparable across runs with the same evaluation grid. A curve with a single
    evaluation has no step range and returns its only value.
    """
    steps, scores = _curve(timesteps, values)
    if steps.size == 1:
        return float(scores[0])
    area = float(np.sum(0.5 * (scores[1:] + scores[:-1]) * np.diff(steps)))
    return area / float(steps[-1] - steps[0])


@dataclass(frozen=True)
class CurveSummary:
    n_evaluations: int
    final_step: int
    final_success: float
    peak_success: float
    steps_to_threshold: int | None
    auc: float


def summarize_curve(frame: pd.DataFrame, threshold: float) -> CurveSummary:
    steps, scores = frame["timesteps"].to_numpy(), frame["success_rate"].to_numpy()
    return CurveSummary(
        n_evaluations=int(steps.size),
        final_step=int(steps[-1]),
        final_success=float(scores[-1]),
        peak_success=float(np.max(scores)),
        steps_to_threshold=steps_to_threshold(steps, scores, threshold),
        auc=learning_curve_auc(steps, scores),
    )


def curve_summary_table(curves: Mapping[int, pd.DataFrame], threshold: float) -> pd.DataFrame:
    """One row per training seed with steps to threshold (NaN if never) and curve AUC."""
    rows = []
    for seed in sorted(curves):
        summary = summarize_curve(curves[seed], threshold)
        rows.append(
            {
                "training_seed": seed,
                "n_evaluations": summary.n_evaluations,
                "final_step": summary.final_step,
                "final_success": summary.final_success,
                "peak_success": summary.peak_success,
                "steps_to_threshold": (
                    math.nan if summary.steps_to_threshold is None else summary.steps_to_threshold
                ),
                "reached_threshold": summary.steps_to_threshold is not None,
                "auc": summary.auc,
            }
        )
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


def aggregate_curves(
    curves: Mapping[int, pd.DataFrame],
    rng: Seed,
    column: str = "success_rate",
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    confidence: float = CONFIDENCE,
) -> pd.DataFrame:
    """Across-seed mean, SD and percentile bootstrap interval of a curve column per step.

    Every seed must share the same evaluation steps. The interval resamples training seeds with
    replacement independently at each step (level L1); with one seed it collapses to that seed's
    value and the SD is NaN.
    """
    if not curves:
        raise ValueError("curves must contain at least one training seed")
    if column not in CURVE_VALUES:
        raise ValueError(f"column must be one of {list(CURVE_VALUES)}, got {column!r}")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be a positive integer, got {n_bootstrap!r}")
    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        raise TypeError(f"confidence must be a number, got {type(confidence).__name__}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")
    seeds = sorted(curves)
    grid = curves[seeds[0]]["timesteps"].to_numpy()
    for seed in seeds[1:]:
        if not np.array_equal(curves[seed]["timesteps"].to_numpy(), grid):
            raise ValueError(f"training seed {seed} has different evaluation steps")
    matrix = np.stack([curves[seed][column].to_numpy(dtype=np.float64) for seed in seeds])
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    tail = 100.0 * (1.0 - confidence) / 2.0
    means = []
    for size in _blocks(n_bootstrap):
        indices = generator.integers(0, len(seeds), size=(size, len(seeds)))
        means.append(np.mean(matrix[indices], axis=1))
    boot = np.concatenate(means)
    low, high = np.percentile(boot, [tail, 100.0 - tail], axis=0)
    return pd.DataFrame(
        {
            "timesteps": grid,
            "n_seeds": len(seeds),
            "mean": np.mean(matrix, axis=0),
            "sd": np.std(matrix, axis=0, ddof=1) if len(seeds) > 1 else math.nan,
            "ci_low": low,
            "ci_high": high,
        },
        columns=list(AGGREGATE_COLUMNS),
    )


def _blocks(total: int) -> list[int]:
    full, rest = divmod(total, _REPLICATE_BLOCK)
    return [_REPLICATE_BLOCK] * full + ([rest] if rest else [])
