from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

Seed = np.random.Generator | int

CONFIDENCE = 0.95
N_BOOTSTRAP = 10_000
N_PERMUTATIONS = 10_000
EXACT_PERMUTATION_MAX_N = 16
EXACT_PERMUTATION_LIMIT = 20
HODGES_LEHMANN_EXACT_MAX_N = 50
NONINFERIORITY_ALPHA = 0.025
_CHUNK_ELEMENTS = 2_000_000
_TOLERANCE = 1e-12


class _Result:
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)  # type: ignore[call-overload]


def _values(name: str, values: ArrayLike, minimum: int = 1) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if array.size < minimum:
        raise ValueError(f"{name} needs at least {minimum} values, got {array.size}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _integer(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def _confidence(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"confidence must be a number, got {type(value).__name__}")
    if not 0.0 < value < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {value}")
    return float(value)


def _iqm_weights(n: int) -> NDArray[np.float64]:
    edges = np.arange(n + 1) / n
    overlap = np.minimum(edges[1:], 0.75) - np.maximum(edges[:-1], 0.25)
    return np.clip(overlap, 0.0, None)


def interquartile_mean(values: ArrayLike) -> float:
    """Mean of the middle 50% of the sorted values (Agarwal et al., 2021).

    Order statistics are weighted by their overlap with the interval [0.25, 0.75] of the
    empirical quantile function, so the trimming is fractional when n is not a multiple of 4.
    It equals ``scipy.stats.trim_mean(values, 0.25)`` whenever n is a multiple of 4.
    """
    array = np.sort(_values("values", values))
    weights = _iqm_weights(array.size)
    return float(np.sum(weights * array) / np.sum(weights))


@dataclass(frozen=True)
class Descriptive(_Result):
    n: int
    mean: float
    sd: float
    median: float
    q1: float
    q3: float
    iqr: float
    iqm: float


def describe(values: ArrayLike) -> Descriptive:
    """Mean, sample SD (ddof=1; NaN for n=1), median, quartiles (linear), IQR and IQM."""
    array = _values("values", values)
    q1, median, q3 = (float(item) for item in np.percentile(array, [25, 50, 75]))
    return Descriptive(
        n=int(array.size),
        mean=float(np.mean(array)),
        sd=float(np.std(array, ddof=1)) if array.size > 1 else math.nan,
        median=median,
        q1=q1,
        q3=q3,
        iqr=q3 - q1,
        iqm=interquartile_mean(array),
    )


@dataclass(frozen=True)
class ProportionInterval(_Result):
    successes: int
    n: int
    estimate: float
    low: float
    high: float
    confidence: float


def wilson_interval(successes: int, n: int, confidence: float = CONFIDENCE) -> ProportionInterval:
    """Wilson score interval for a binomial proportion."""
    trials = _integer("n", n, 1)
    count = _integer("successes", successes, 0)
    if count > trials:
        raise ValueError(f"successes must not exceed n, got {count} > {trials}")
    level = _confidence(confidence)
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    p = count / trials
    denominator = 1.0 + z**2 / trials
    center = (p + z**2 / (2.0 * trials)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / trials + z**2 / (4.0 * trials**2)) / denominator
    return ProportionInterval(
        successes=count,
        n=trials,
        estimate=p,
        low=0.0 if count == 0 else max(0.0, center - half),
        high=1.0 if count == trials else min(1.0, center + half),
        confidence=level,
    )
