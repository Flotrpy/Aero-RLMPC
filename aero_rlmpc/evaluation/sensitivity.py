from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aero_rlmpc.envs import LandingConfig

DEFAULT_V_SOFT = (0.05, 0.10, 0.20)
DEFAULT_D_PAD = (0.025, 0.05, 0.10)
GROUP_COLUMNS = ("controller", "training_seed", "split")
REQUIRED_COLUMNS = (
    *GROUP_COLUMNS,
    "touchdown_miss",
    "touchdown_speed",
    "touchdown_abs_theta",
    "touchdown_abs_omega",
)
SENSITIVITY_COLUMNS = (
    *GROUP_COLUMNS,
    "v_soft",
    "d_pad",
    "tilt",
    "rate",
    "successes",
    "n",
    "success_rate",
)


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return float(value)


@dataclass(frozen=True)
class ThresholdSet:
    v_soft: float
    d_pad: float
    tilt: float
    rate: float

    def __post_init__(self) -> None:
        for name in ("v_soft", "d_pad", "tilt", "rate"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))


def frozen_thresholds(landing: LandingConfig) -> ThresholdSet:
    if not isinstance(landing, LandingConfig):
        raise TypeError(f"landing must be LandingConfig, got {type(landing).__name__}")
    return ThresholdSet(landing.soft_speed, landing.pad_half_width, landing.tilt, landing.rate)


def _levels(name: str, values: Sequence[float]) -> tuple[float, ...]:
    if isinstance(values, str | bytes):
        raise TypeError(f"{name} must be a sequence of numbers")
    levels = tuple(_positive(f"{name}[{index}]", item) for index, item in enumerate(values))
    if not levels:
        raise ValueError(f"{name} must not be empty")
    if len(set(levels)) != len(levels):
        raise ValueError(f"{name} must not repeat values")
    return levels


def threshold_grid(
    landing: LandingConfig,
    v_soft: Sequence[float] = DEFAULT_V_SOFT,
    d_pad: Sequence[float] = DEFAULT_D_PAD,
) -> tuple[ThresholdSet, ...]:
    base = frozen_thresholds(landing)
    return tuple(
        ThresholdSet(speed, pad, base.tilt, base.rate)
        for speed, pad in product(_levels("v_soft", v_soft), _levels("d_pad", d_pad))
    )


def _require(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing columns {missing}")


def rescore(frame: pd.DataFrame, thresholds: ThresholdSet) -> NDArray[np.bool_]:
    if not isinstance(thresholds, ThresholdSet):
        raise TypeError(f"thresholds must be ThresholdSet, got {type(thresholds).__name__}")
    _require(frame, REQUIRED_COLUMNS)
    miss, speed, theta, omega = (
        frame[name].to_numpy(dtype=np.float64)
        for name in (
            "touchdown_miss",
            "touchdown_speed",
            "touchdown_abs_theta",
            "touchdown_abs_omega",
        )
    )
    return (
        (miss <= thresholds.d_pad)
        & (speed <= thresholds.v_soft)
        & (theta <= thresholds.tilt)
        & (omega <= thresholds.rate)
    )


def rescore_success(frame: pd.DataFrame, grid: Sequence[ThresholdSet]) -> pd.DataFrame:
    _require(frame, REQUIRED_COLUMNS)
    tables = []
    for thresholds in grid:
        scored = frame[list(GROUP_COLUMNS)].assign(success=rescore(frame, thresholds))
        counts = (
            scored.groupby(list(GROUP_COLUMNS), dropna=False, sort=True)["success"]
            .agg(successes="sum", n="count")
            .reset_index()
        )
        counts["v_soft"] = thresholds.v_soft
        counts["d_pad"] = thresholds.d_pad
        counts["tilt"] = thresholds.tilt
        counts["rate"] = thresholds.rate
        counts["success_rate"] = counts["successes"] / counts["n"]
        tables.append(counts)
    if not tables:
        raise ValueError("grid must not be empty")
    table = pd.concat(tables, ignore_index=True)[list(SENSITIVITY_COLUMNS)]
    return table.astype({"successes": "int64", "n": "int64", "training_seed": "Int64"})
