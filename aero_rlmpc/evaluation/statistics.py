from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Mapping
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
TRIM_PROPORTION = 0.2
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


def _generator(rng: Seed) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, bool) or not isinstance(rng, int | np.integer):
        raise TypeError(f"rng must be a Generator or an integer seed, got {type(rng).__name__}")
    return np.random.default_rng(int(rng))


def _flags(name: str, values: ArrayLike) -> NDArray[np.bool_]:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if array.dtype != np.bool_:
        if not np.issubdtype(array.dtype, np.number) or not np.all(np.isin(array, (0, 1))):
            raise ValueError(f"{name} must hold booleans or 0/1 values")
        array = array.astype(np.bool_)
    return array


def _paired_flags(
    first: ArrayLike, second: ArrayLike
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    left, right = _flags("first", first), _flags("second", second)
    if left.shape != right.shape:
        raise ValueError(f"paired samples differ in length: {left.size} != {right.size}")
    return left, right


def _pair(first: ArrayLike, second: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    left, right = _values("first", first), _values("second", second)
    if left.shape != right.shape:
        raise ValueError(f"paired samples differ in length: {left.size} != {right.size}")
    return left, right


def _differences(first: ArrayLike, second: ArrayLike) -> NDArray[np.float64]:
    left, right = _pair(first, second)
    return left - right


@dataclass(frozen=True)
class McNemarResult(_Result):
    n: int
    both: int
    first_only: int
    second_only: int
    neither: int
    discordant: int
    p_value: float


def mcnemar_exact(first: ArrayLike, second: ArrayLike) -> McNemarResult:
    """Exact McNemar test: two-sided binomial test of the discordant pairs at p = 1/2.

    ``first_only`` (b) counts pairs true only for the first sample and ``second_only`` (c)
    pairs true only for the second. With no discordant pairs the p-value is 1.
    """
    left, right = _paired_flags(first, second)
    b = int(np.sum(left & ~right))
    c = int(np.sum(~left & right))
    discordant = b + c
    p_value = 1.0 if discordant == 0 else float(stats.binomtest(min(b, c), discordant).pvalue)
    return McNemarResult(
        n=int(left.size),
        both=int(np.sum(left & right)),
        first_only=b,
        second_only=c,
        neither=int(np.sum(~left & ~right)),
        discordant=discordant,
        p_value=p_value,
    )


@dataclass(frozen=True)
class DifferenceProfile(_Result):
    n: int
    n_zero: int
    zero_fraction: float
    n_tied_abs: int
    skewness: float
    excess_kurtosis: float


def difference_profile(differences: ArrayLike) -> DifferenceProfile:
    """Zeros, tied absolute differences and shape of the paired differences (spec 9.2.5).

    ``n_tied_abs`` counts nonzero differences sharing their absolute value with another one.
    Skewness is the moment coefficient g1 and ``excess_kurtosis`` is g2 = m4 / m2^2 - 3; both
    are NaN for fewer than three values or when all differences are equal.
    """
    d = _values("differences", differences)
    nonzero = np.abs(d[d != 0.0])
    _, multiplicity = np.unique(nonzero, return_counts=True)
    zeros = int(d.size - nonzero.size)
    centered = d - np.mean(d)
    # Moments of the rescaled values: the coefficients are scale free, and rescaling keeps tiny
    # (or huge) differences from underflowing (or overflowing) the powers of the variance.
    spread = float(np.max(np.abs(centered)))
    scaled = centered / spread if spread > 0.0 else centered
    m2 = float(np.mean(scaled**2))
    shaped = d.size >= 3 and m2 > 0.0
    return DifferenceProfile(
        n=int(d.size),
        n_zero=zeros,
        zero_fraction=zeros / d.size,
        n_tied_abs=int(np.sum(multiplicity[multiplicity > 1])),
        skewness=float(np.mean(scaled**3) / m2**1.5) if shaped else math.nan,
        excess_kurtosis=float(np.mean(scaled**4) / m2**2 - 3.0) if shaped else math.nan,
    )


@dataclass(frozen=True)
class TouchdownPairing(_Result):
    n_pairs: int
    n_both: int
    n_excluded: int
    excluded_fraction: float
    first_missing_only: int
    second_missing_only: int
    neither: int


def pair_touchdown_conditional(
    first: ArrayLike, second: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], TouchdownPairing]:
    """Keep the pairs where both controllers touched down (NaN marks no touchdown).

    Returns the retained values of both controllers and the exclusion counts, split by which
    controller failed to touch down (spec 9.2.5). Conditioning on touchdown can introduce
    selection bias, so results based on these pairs are secondary.
    """
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.ndim != 1 or left.size == 0:
        raise ValueError("first must be a non-empty one-dimensional array")
    if left.shape != right.shape:
        raise ValueError(f"paired samples differ in length: {left.size} != {right.size}")
    if np.any(np.isinf(left)) or np.any(np.isinf(right)):
        raise ValueError("samples must not contain infinities")
    missing_left, missing_right = np.isnan(left), np.isnan(right)
    keep = ~missing_left & ~missing_right
    excluded = int(left.size - np.sum(keep))
    return (
        left[keep],
        right[keep],
        TouchdownPairing(
            n_pairs=int(left.size),
            n_both=int(np.sum(keep)),
            n_excluded=excluded,
            excluded_fraction=excluded / left.size,
            first_missing_only=int(np.sum(missing_left & ~missing_right)),
            second_missing_only=int(np.sum(~missing_left & missing_right)),
            neither=int(np.sum(missing_left & missing_right)),
        ),
    )


def _percentile_ci(samples: NDArray[np.float64], confidence: float) -> tuple[float, float]:
    tail = 100.0 * (1.0 - confidence) / 2.0
    low, high = np.percentile(samples, [tail, 100.0 - tail])
    return float(low), float(high)


def _chunks(total: int, per_replicate: int) -> list[int]:
    size = max(1, _CHUNK_ELEMENTS // max(per_replicate, 1))
    full, rest = divmod(total, size)
    return [size] * full + ([rest] if rest else [])


def _bootstrap_means(
    values: NDArray[np.float64], rng: np.random.Generator, n_bootstrap: int
) -> NDArray[np.float64]:
    means = []
    for size in _chunks(n_bootstrap, values.size):
        indices = rng.integers(0, values.size, size=(size, values.size))
        means.append(np.mean(values[indices], axis=1))
    return np.concatenate(means)


def _sign_flip_p_value(
    d: NDArray[np.float64], rng: np.random.Generator, exact_max_n: int, n_permutations: int
) -> tuple[float, str, int]:
    n = d.size
    observed = abs(float(np.sum(d))) - _TOLERANCE * max(1.0, float(np.sum(np.abs(d))))
    if n <= exact_max_n:
        bits = np.arange(n)
        extreme = 0
        block = max(1, _CHUNK_ELEMENTS // n)
        for start in range(0, 2**n, block):
            patterns = (np.arange(start, min(start + block, 2**n))[:, None] >> bits) & 1
            extreme += int(np.sum(np.abs((2.0 * patterns - 1.0) @ d) >= observed))
        return extreme / 2**n, "exact", 2**n
    extreme = 0
    for size in _chunks(n_permutations, n):
        flips = 2.0 * rng.integers(0, 2, size=(size, n)) - 1.0
        extreme += int(np.sum(np.abs(flips @ d) >= observed))
    return (1 + extreme) / (1 + n_permutations), "monte_carlo", n_permutations


@dataclass(frozen=True)
class MeanDifferenceResult(_Result):
    profile: DifferenceProfile
    mean_difference: float
    ci_low: float
    ci_high: float
    confidence: float
    n_bootstrap: int
    p_value: float
    permutation_method: str
    n_permutations: int


def mean_difference_test(
    first: ArrayLike,
    second: ArrayLike,
    rng: Seed,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    n_permutations: int = N_PERMUTATIONS,
    exact_max_n: int = EXACT_PERMUTATION_MAX_N,
    confidence: float = CONFIDENCE,
) -> MeanDifferenceResult:
    """Mean estimand: paired mean difference (first - second).

    The interval is the percentile bootstrap of the mean of the paired differences. The test
    is the paired sign-flip permutation test of the mean: exact enumeration of all 2^n sign
    patterns when n <= ``exact_max_n``, otherwise ``n_permutations`` random sign patterns with
    the +1 corrected p-value (1 + extreme) / (1 + n_permutations). Two-sided; the procedure
    never switches with the data.
    """
    generator = _generator(rng)
    d = _differences(first, second)
    level = _confidence(confidence)
    resamples = _integer("n_bootstrap", n_bootstrap, 1)
    permutations = _integer("n_permutations", n_permutations, 1)
    threshold = _integer("exact_max_n", exact_max_n, 0)
    if threshold > EXACT_PERMUTATION_LIMIT:
        raise ValueError(f"exact_max_n must not exceed {EXACT_PERMUTATION_LIMIT}, got {threshold}")
    low, high = _percentile_ci(_bootstrap_means(d, generator, resamples), level)
    p_value, method, used = _sign_flip_p_value(d, generator, threshold, permutations)
    return MeanDifferenceResult(
        profile=difference_profile(d),
        mean_difference=float(np.mean(d)),
        ci_low=low,
        ci_high=high,
        confidence=level,
        n_bootstrap=resamples,
        p_value=p_value,
        permutation_method=method,
        n_permutations=used,
    )


@dataclass(frozen=True)
class PairedTTestResult(_Result):
    profile: DifferenceProfile
    mean_difference: float
    statistic: float
    df: float
    p_value: float
    ci_low: float
    ci_high: float
    confidence: float


def paired_t_test(
    first: ArrayLike, second: ArrayLike, confidence: float = CONFIDENCE
) -> PairedTTestResult:
    """Sensitivity analysis for the mean estimand: two-sided paired t-test (first - second).

    Wraps ``scipy.stats.ttest_rel`` and its t-based interval for the mean difference. It needs
    at least two pairs. When every difference is equal up to rounding (relative 1e-12) the
    variance is zero: a zero difference
    gives a NaN statistic and p = 1, a nonzero one an infinite statistic and p = 0, and the
    interval collapses to the mean.
    """
    left, right = _values("first", first, 2), _values("second", second, 2)
    if left.shape != right.shape:
        raise ValueError(f"paired samples differ in length: {left.size} != {right.size}")
    level = _confidence(confidence)
    d = left - right
    mean = float(np.mean(d))
    scale = _TOLERANCE * max(1.0, float(np.max(np.abs(d))))
    if np.ptp(d) <= scale:
        zero = abs(mean) <= scale
        return PairedTTestResult(
            profile=difference_profile(d),
            mean_difference=mean,
            statistic=math.nan if zero else math.copysign(math.inf, mean),
            df=float(d.size - 1),
            p_value=1.0 if zero else 0.0,
            ci_low=mean,
            ci_high=mean,
            confidence=level,
        )
    outcome = stats.ttest_rel(left, right)
    interval = outcome.confidence_interval(level)
    return PairedTTestResult(
        profile=difference_profile(d),
        mean_difference=mean,
        statistic=float(outcome.statistic),
        df=float(outcome.df),
        p_value=float(outcome.pvalue),
        ci_low=float(interval.low),
        ci_high=float(interval.high),
        confidence=level,
    )


@dataclass(frozen=True)
class TrimmedMeanResult(_Result):
    profile: DifferenceProfile
    proportion: float
    n_trimmed_per_side: int
    trimmed_mean_difference: float
    ci_low: float
    ci_high: float
    confidence: float
    n_bootstrap: int
    p_value: float
    permutation_method: str
    n_permutations: int


def _trim_proportion(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"proportion must be a number, got {type(value).__name__}")
    if not 0.0 <= value < 0.5:
        raise ValueError(f"proportion must lie in [0, 0.5), got {value}")
    return float(value)


def _trimmed_sign_flip_p_value(
    d: NDArray[np.float64],
    proportion: float,
    rng: np.random.Generator,
    exact_max_n: int,
    n_permutations: int,
) -> tuple[float, str, int]:
    n = d.size
    observed = abs(float(stats.trim_mean(d, proportion))) - _TOLERANCE * max(
        1.0, float(np.sum(np.abs(d)))
    )
    if n <= exact_max_n:
        bits = np.arange(n)
        extreme = 0
        block = max(1, _CHUNK_ELEMENTS // n)
        for start in range(0, 2**n, block):
            patterns = (np.arange(start, min(start + block, 2**n))[:, None] >> bits) & 1
            statistic = stats.trim_mean((2.0 * patterns - 1.0) * d, proportion, axis=1)
            extreme += int(np.sum(np.abs(statistic) >= observed))
        return extreme / 2**n, "exact", 2**n
    extreme = 0
    for size in _chunks(n_permutations, n):
        flips = (2.0 * rng.integers(0, 2, size=(size, n)) - 1.0) * d
        extreme += int(np.sum(np.abs(stats.trim_mean(flips, proportion, axis=1)) >= observed))
    return (1 + extreme) / (1 + n_permutations), "monte_carlo", n_permutations


def trimmed_mean_test(
    first: ArrayLike,
    second: ArrayLike,
    rng: Seed,
    *,
    proportion: float = TRIM_PROPORTION,
    n_bootstrap: int = N_BOOTSTRAP,
    n_permutations: int = N_PERMUTATIONS,
    exact_max_n: int = EXACT_PERMUTATION_MAX_N,
    confidence: float = CONFIDENCE,
) -> TrimmedMeanResult:
    """Sensitivity analysis for the mean estimand: trimmed mean of the paired differences.

    The statistic is ``scipy.stats.trim_mean(first - second, proportion)``, which cuts
    ``int(proportion * n)`` differences from each tail. The interval is the percentile
    bootstrap of that statistic. The two-sided test is the paired sign-flip permutation test
    of the trimmed mean, exact when n <= ``exact_max_n`` and otherwise Monte Carlo with the
    +1 corrected p-value.
    """
    generator = _generator(rng)
    d = _differences(first, second)
    trim = _trim_proportion(proportion)
    level = _confidence(confidence)
    resamples = _integer("n_bootstrap", n_bootstrap, 1)
    permutations = _integer("n_permutations", n_permutations, 1)
    threshold = _integer("exact_max_n", exact_max_n, 0)
    if threshold > EXACT_PERMUTATION_LIMIT:
        raise ValueError(f"exact_max_n must not exceed {EXACT_PERMUTATION_LIMIT}, got {threshold}")
    boot = []
    for size in _chunks(resamples, d.size):
        indices = generator.integers(0, d.size, size=(size, d.size))
        boot.append(stats.trim_mean(d[indices], trim, axis=1))
    low, high = _percentile_ci(np.concatenate(boot), level)
    p_value, method, used = _trimmed_sign_flip_p_value(d, trim, generator, threshold, permutations)
    return TrimmedMeanResult(
        profile=difference_profile(d),
        proportion=trim,
        n_trimmed_per_side=int(trim * d.size),
        trimmed_mean_difference=float(stats.trim_mean(d, trim)),
        ci_low=low,
        ci_high=high,
        confidence=level,
        n_bootstrap=resamples,
        p_value=p_value,
        permutation_method=method,
        n_permutations=used,
    )


@dataclass(frozen=True)
class WilcoxonResult(_Result):
    zero_method: str
    statistic: float
    p_value: float


def wilcoxon_signed_rank(differences: ArrayLike, zero_method: str) -> WilcoxonResult:
    """``scipy.stats.wilcoxon`` two-sided with the given zero method and ``method="auto"``.

    When every difference is zero the statistic is NaN and the p-value 1.
    """
    d = _values("differences", differences)
    if not np.any(d != 0.0):
        return WilcoxonResult(zero_method, math.nan, 1.0)
    result = stats.wilcoxon(d, zero_method=zero_method)
    return WilcoxonResult(zero_method, float(result.statistic), float(result.pvalue))


def _signed_rank_cdf(n: int) -> NDArray[np.float64]:
    pmf = np.zeros(n * (n + 1) // 2 + 1)
    pmf[0] = 1.0
    for rank in range(1, n + 1):
        shifted = np.zeros_like(pmf)
        shifted[rank:] = pmf[:-rank]
        pmf = 0.5 * (pmf + shifted)
    return np.cumsum(pmf)


def rank_biserial(differences: ArrayLike) -> float:
    """Matched-pairs rank-biserial correlation (Kerby, 2014), zeros dropped; NaN if none remain."""
    d = _values("differences", differences)
    nonzero = d[d != 0.0]
    if nonzero.size == 0:
        return math.nan
    ranks = stats.rankdata(np.abs(nonzero))
    positive = float(np.sum(ranks[nonzero > 0.0]))
    return (2.0 * positive - float(np.sum(ranks))) / float(np.sum(ranks))


@dataclass(frozen=True)
class HodgesLehmannResult(_Result):
    estimate: float
    ci_low: float
    ci_high: float
    ci_method: str
    achieved_confidence: float
    confidence: float


def hodges_lehmann(differences: ArrayLike, confidence: float = CONFIDENCE) -> HodgesLehmannResult:
    """Hodges-Lehmann pseudo-median with a distribution-free interval.

    The estimate is the median of all n(n+1)/2 Walsh averages (zeros included). The interval
    uses order statistics of the sorted Walsh averages, W(c+1) to W(M-c), where c comes from
    the null distribution of the signed-rank statistic: exact for n <= 50, a normal
    approximation above. The exact method is conservative and its achieved confidence can
    fall below the request for very small n.
    """
    d = _values("differences", differences)
    level = _confidence(confidence)
    n = d.size
    first, second = np.triu_indices(n)
    walsh = np.sort((d[first] + d[second]) / 2.0)
    half = (1.0 - level) / 2.0
    if n <= HODGES_LEHMANN_EXACT_MAX_N:
        cdf = _signed_rank_cdf(n)
        cut = max(int(np.sum(cdf <= half + _TOLERANCE)) - 1, 0)
        achieved = 1.0 - 2.0 * float(cdf[cut])
        method = "exact"
    else:
        mean = n * (n + 1) / 4.0
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        cut = max(math.floor(mean - float(stats.norm.ppf(1.0 - half)) * sd), 0)
        achieved = 1.0 - 2.0 * float(stats.norm.cdf((cut + 0.5 - mean) / sd))
        method = "normal_approximation"
    return HodgesLehmannResult(
        estimate=float(np.median(walsh)),
        ci_low=float(walsh[cut]),
        ci_high=float(walsh[walsh.size - 1 - cut]),
        ci_method=method,
        achieved_confidence=achieved,
        confidence=level,
    )


@dataclass(frozen=True)
class LocationShiftResult(_Result):
    profile: DifferenceProfile
    wilcoxon_pratt: WilcoxonResult
    wilcoxon_wilcox: WilcoxonResult
    wilcoxon_zsplit: WilcoxonResult
    hodges_lehmann: HodgesLehmannResult
    rank_biserial: float


def location_shift_test(
    first: ArrayLike, second: ArrayLike, confidence: float = CONFIDENCE
) -> LocationShiftResult:
    """Location-shift estimand: Wilcoxon signed-rank (Pratt primary), HL estimate, effect size.

    ``wilcoxon_wilcox`` and ``wilcoxon_zsplit`` are zero-handling sensitivity analyses.
    """
    d = _differences(first, second)
    return LocationShiftResult(
        profile=difference_profile(d),
        wilcoxon_pratt=wilcoxon_signed_rank(d, "pratt"),
        wilcoxon_wilcox=wilcoxon_signed_rank(d, "wilcox"),
        wilcoxon_zsplit=wilcoxon_signed_rank(d, "zsplit"),
        hodges_lehmann=hodges_lehmann(d, confidence),
        rank_biserial=rank_biserial(d),
    )


@dataclass(frozen=True)
class SignTestResult(_Result):
    profile: DifferenceProfile
    n_positive: int
    n_negative: int
    n_zero_dropped: int
    p_value: float
    median_difference: float
    ci_low: float
    ci_high: float
    confidence: float
    achieved_confidence: float


def median_difference_test(
    first: ArrayLike, second: ArrayLike, confidence: float = CONFIDENCE
) -> SignTestResult:
    """Median estimand: exact two-sided sign test (zeros dropped) and an order-statistic CI.

    The interval is [d(k), d(n+1-k)] over all n sorted differences with the largest k whose
    binomial tail P(B <= k-1) is at most (1 - confidence) / 2, B ~ Binomial(n, 1/2); its
    coverage is 1 - 2 P(B <= k-1), reported as ``achieved_confidence``.
    """
    d = _differences(first, second)
    level = _confidence(confidence)
    positive = int(np.sum(d > 0.0))
    negative = int(np.sum(d < 0.0))
    informative = positive + negative
    p_value = 1.0 if informative == 0 else float(stats.binomtest(positive, informative).pvalue)
    n = d.size
    cdf = stats.binom.cdf(np.arange(n), n, 0.5)
    k = max(int(np.sum(cdf <= (1.0 - level) / 2.0 + _TOLERANCE)), 1)
    ordered = np.sort(d)
    return SignTestResult(
        profile=difference_profile(d),
        n_positive=positive,
        n_negative=negative,
        n_zero_dropped=n - informative,
        p_value=p_value,
        median_difference=float(np.median(d)),
        ci_low=float(ordered[k - 1]),
        ci_high=float(ordered[n - k]),
        confidence=level,
        achieved_confidence=1.0 - 2.0 * float(cdf[k - 1]),
    )


def _matrix(name: str, values: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty (seeds, episodes) matrix")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class PairedBootstrapResult(_Result):
    n: int
    n_bootstrap: int
    confidence: float
    mean_first: float
    mean_second: float
    difference: float
    first_low: float
    first_high: float
    second_low: float
    second_high: float
    difference_low: float
    difference_high: float


def paired_bootstrap(
    first: ArrayLike,
    second: ArrayLike,
    rng: Seed,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    confidence: float = CONFIDENCE,
) -> PairedBootstrapResult:
    """Paired episode bootstrap for controllers without training seeds (level L2).

    Every resample draws one set of episode indices that is applied to both controllers, so
    the pairing is preserved in the intervals of both means and of their difference
    (first - second). Percentile intervals.
    """
    generator = _generator(rng)
    left, right = _pair(first, second)
    level = _confidence(confidence)
    resamples = _integer("n_bootstrap", n_bootstrap, 1)
    first_means, second_means = [], []
    for size in _chunks(resamples, left.size):
        indices = generator.integers(0, left.size, size=(size, left.size))
        first_means.append(np.mean(left[indices], axis=1))
        second_means.append(np.mean(right[indices], axis=1))
    first_boot, second_boot = np.concatenate(first_means), np.concatenate(second_means)
    first_low, first_high = _percentile_ci(first_boot, level)
    second_low, second_high = _percentile_ci(second_boot, level)
    difference_low, difference_high = _percentile_ci(first_boot - second_boot, level)
    return PairedBootstrapResult(
        n=int(left.size),
        n_bootstrap=resamples,
        confidence=level,
        mean_first=float(np.mean(left)),
        mean_second=float(np.mean(right)),
        difference=float(np.mean(left) - np.mean(right)),
        first_low=first_low,
        first_high=first_high,
        second_low=second_low,
        second_high=second_high,
        difference_low=difference_low,
        difference_high=difference_high,
    )


@dataclass(frozen=True)
class SeedBootstrapResult(_Result):
    seeds_per_stratum: tuple[tuple[str, int], ...]
    n_bootstrap: int
    confidence: float
    mean: float
    mean_low: float
    mean_high: float
    iqm: float
    iqm_low: float
    iqm_high: float


def seed_level_bootstrap(
    per_seed: Mapping[str, ArrayLike] | ArrayLike,
    rng: Seed,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    confidence: float = CONFIDENCE,
) -> SeedBootstrapResult:
    """Seed-level stratified bootstrap of per-seed means (level L1; Agarwal et al., 2021).

    ``per_seed`` maps each stratum (split) to the per-seed mean metric of every independent
    training seed. Each replicate resamples the seeds of every stratum with replacement,
    independently across strata, pools the resampled values and records their mean and
    interquartile mean. Percentile intervals; the point estimates use the original pooled
    values.
    """
    generator = _generator(rng)
    strata = dict(per_seed) if isinstance(per_seed, Mapping) else {"all": per_seed}
    if not strata:
        raise ValueError("per_seed must contain at least one stratum")
    groups = {str(name): _values(f"per_seed[{name!r}]", values) for name, values in strata.items()}
    level = _confidence(confidence)
    resamples = _integer("n_bootstrap", n_bootstrap, 1)
    pooled = np.concatenate(list(groups.values()))
    weights = _iqm_weights(pooled.size)
    means, iqms = [], []
    for size in _chunks(resamples, pooled.size):
        draws = np.concatenate(
            [
                values[generator.integers(0, values.size, size=(size, values.size))]
                for values in groups.values()
            ],
            axis=1,
        )
        means.append(np.mean(draws, axis=1))
        iqms.append(np.sum(np.sort(draws, axis=1) * weights, axis=1) / np.sum(weights))
    mean_low, mean_high = _percentile_ci(np.concatenate(means), level)
    iqm_low, iqm_high = _percentile_ci(np.concatenate(iqms), level)
    return SeedBootstrapResult(
        seeds_per_stratum=tuple((name, int(values.size)) for name, values in groups.items()),
        n_bootstrap=resamples,
        confidence=level,
        mean=float(np.mean(pooled)),
        mean_low=mean_low,
        mean_high=mean_high,
        iqm=interquartile_mean(pooled),
        iqm_low=iqm_low,
        iqm_high=iqm_high,
    )


@dataclass(frozen=True)
class HierarchicalBootstrapResult(_Result):
    analysis: str
    mode: str
    n_seeds_first: int
    n_seeds_second: int
    n_episodes: int
    n_bootstrap: int
    confidence: float
    difference: float
    ci_low: float
    ci_high: float


def hierarchical_bootstrap(
    first: ArrayLike,
    second: ArrayLike,
    rng: Seed,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    confidence: float = CONFIDENCE,
) -> HierarchicalBootstrapResult:
    """Two-stage (seeds, then episodes within seed) bootstrap: a sensitivity analysis.

    It checks whether the conclusions change when episode-level resampling variation is added
    to seed-level variation; it makes no claim about being conservative or about the true
    variance. ``first`` is a (seeds, episodes) matrix of a learned controller. ``second`` is
    either the (episodes,) vector of a controller without training seeds, giving paired
    differences on the same episodes ("paired_reference"), or a (seeds, episodes) matrix of
    another learned controller on the same episode set ("independent_groups"), whose seeds
    are resampled independently of the first group's. Each replicate resamples seeds with
    replacement, then, for the j-th resampled seed of each controller, the episodes with
    replacement using the same episode indices for every controller (slot j). The statistic
    is the difference of the controllers' grand means (first - second); percentile interval.
    """
    generator = _generator(rng)
    left = _matrix("first", first)
    paired = np.ndim(second) == 1
    right = _values("second", second) if paired else _matrix("second", second)
    if right.shape[-1] != left.shape[1]:
        raise ValueError("first and second must cover the same number of episodes")
    level = _confidence(confidence)
    resamples = _integer("n_bootstrap", n_bootstrap, 1)
    seeds_first = left.shape[0]
    seeds_second = seeds_first if paired else right.shape[0]
    episodes = left.shape[1]
    slots = max(seeds_first, seeds_second)
    table = left - right if paired else left
    estimates = []
    for size in _chunks(resamples, slots * episodes):
        chosen_first = generator.integers(0, seeds_first, size=(size, seeds_first))
        draws = generator.integers(0, episodes, size=(size, slots, episodes))
        value = np.mean(table[chosen_first[:, :, None], draws[:, :seeds_first, :]], axis=(1, 2))
        if not paired:
            chosen_second = generator.integers(0, seeds_second, size=(size, seeds_second))
            value = value - np.mean(
                right[chosen_second[:, :, None], draws[:, :seeds_second, :]], axis=(1, 2)
            )
        estimates.append(value)
    low, high = _percentile_ci(np.concatenate(estimates), level)
    return HierarchicalBootstrapResult(
        analysis="sensitivity",
        mode="paired_reference" if paired else "independent_groups",
        n_seeds_first=seeds_first,
        n_seeds_second=seeds_second,
        n_episodes=episodes,
        n_bootstrap=resamples,
        confidence=level,
        difference=float(np.mean(left) - np.mean(right)),
        ci_low=low,
        ci_high=high,
    )


def min_attainable_p_signed_rank(n: int) -> float:
    """Smallest exact two-sided p of a sign-flip or signed-rank test on n nonzero differences."""
    return min(1.0, 2.0 ** (1 - _integer("n", n, 1)))


def min_attainable_p_mann_whitney(n_first: int, n_second: int) -> float:
    """Smallest exact two-sided Mann-Whitney U p-value for groups of the given sizes."""
    first, second = _integer("n_first", n_first, 1), _integer("n_second", n_second, 1)
    return min(1.0, 2.0 / math.comb(first + second, first))


@dataclass(frozen=True)
class SeedPairedResult(_Result):
    n_seeds: int
    mean_difference: float
    ci_low: float
    ci_high: float
    confidence: float
    sign_flip_p_value: float
    permutation_method: str
    wilcoxon_pratt: WilcoxonResult
    min_attainable_p: float
    profile: DifferenceProfile


def seed_paired_comparison(
    learned: ArrayLike,
    reference: ArrayLike | float,
    rng: Seed,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    n_permutations: int = N_PERMUTATIONS,
    exact_max_n: int = EXACT_PERMUTATION_MAX_N,
    confidence: float = CONFIDENCE,
) -> SeedPairedResult:
    """Learned vs. non-learned across training seeds (level L1).

    ``learned`` holds one metric per seed and ``reference`` the matching value of the
    non-learned controller on the identical episodes (a scalar or one value per seed), so
    d_s = learned_s - reference. Inference is across seeds on {d_s}: percentile bootstrap
    interval of the mean, exact sign-flip permutation test (Monte Carlo above
    ``exact_max_n`` seeds) and the Pratt-handled Wilcoxon signed-rank test.
    ``min_attainable_p`` is the smallest two-sided exact p for this number of seeds.
    """
    scores = _values("learned", learned)
    baseline = np.broadcast_to(np.asarray(reference, dtype=np.float64), scores.shape)
    outcome = mean_difference_test(
        scores,
        baseline,
        rng,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        exact_max_n=exact_max_n,
        confidence=confidence,
    )
    return SeedPairedResult(
        n_seeds=int(scores.size),
        mean_difference=outcome.mean_difference,
        ci_low=outcome.ci_low,
        ci_high=outcome.ci_high,
        confidence=outcome.confidence,
        sign_flip_p_value=outcome.p_value,
        permutation_method=outcome.permutation_method,
        wilcoxon_pratt=wilcoxon_signed_rank(scores - baseline, "pratt"),
        min_attainable_p=min_attainable_p_signed_rank(int(scores.size)),
        profile=outcome.profile,
    )


def probability_of_improvement(first: ArrayLike, second: ArrayLike) -> float:
    """P(X > Y) over all pairs of values, ties counting one half (Agarwal et al., 2021)."""
    left, right = _values("first", first), _values("second", second)
    difference = left[:, None] - right[None, :]
    return float(np.mean((difference > 0.0) + 0.5 * (difference == 0.0)))


@dataclass(frozen=True)
class IndependentSeedsResult(_Result):
    n_first: int
    n_second: int
    mean_first: float
    mean_second: float
    difference: float
    ci_low: float
    ci_high: float
    confidence: float
    n_bootstrap: int
    mann_whitney_u: float
    mann_whitney_p_value: float
    welch_t: float
    welch_p_value: float
    welch_df: float
    probability_of_improvement: float
    min_attainable_p: float


def independent_seed_groups(
    first: ArrayLike,
    second: ArrayLike,
    rng: Seed,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    confidence: float = CONFIDENCE,
) -> IndependentSeedsResult:
    """Learned vs. learned: two independent groups of training seeds (level L1).

    Both groups are evaluated on the identical episode set. The interval is the percentile
    bootstrap of the difference in seed-level means (seeds resampled within each group
    independently). Tests: two-sided Mann-Whitney U (``scipy.stats.mannwhitneyu``,
    ``method="auto"``, exact for small tie-free groups) and, as a sensitivity check, Welch's
    t-test. Each group needs at least two seeds.
    """
    generator = _generator(rng)
    left, right = _values("first", first, 2), _values("second", second, 2)
    level = _confidence(confidence)
    resamples = _integer("n_bootstrap", n_bootstrap, 1)
    differences = []
    for size in _chunks(resamples, left.size + right.size):
        mean_left = np.mean(left[generator.integers(0, left.size, size=(size, left.size))], axis=1)
        mean_right = np.mean(
            right[generator.integers(0, right.size, size=(size, right.size))], axis=1
        )
        differences.append(mean_left - mean_right)
    low, high = _percentile_ci(np.concatenate(differences), level)
    rank = stats.mannwhitneyu(left, right, alternative="two-sided")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        welch = stats.ttest_ind(left, right, equal_var=False)
    return IndependentSeedsResult(
        n_first=int(left.size),
        n_second=int(right.size),
        mean_first=float(np.mean(left)),
        mean_second=float(np.mean(right)),
        difference=float(np.mean(left) - np.mean(right)),
        ci_low=low,
        ci_high=high,
        confidence=level,
        n_bootstrap=resamples,
        mann_whitney_u=float(rank.statistic),
        mann_whitney_p_value=float(rank.pvalue),
        welch_t=float(welch.statistic),
        welch_p_value=float(welch.pvalue),
        welch_df=float(welch.df),
        probability_of_improvement=probability_of_improvement(left, right),
        min_attainable_p=min_attainable_p_mann_whitney(left.size, right.size),
    )


@dataclass(frozen=True)
class NonInferiorityResult(_Result):
    method: str
    n: int
    margin: float
    alpha: float
    treatment_rate: float
    control_rate: float
    difference: float
    treatment_only: int
    control_only: int
    discordant: int
    z: float
    p_value: float
    noninferior: bool
    wald_upper: float


def _tango_z(treatment_only: int, control_only: int, n: int, margin: float) -> float:
    neither = n - treatment_only - control_only
    complement = 1.0 - margin
    linear = (
        treatment_only * complement
        + control_only * (complement - 2.0 * margin)
        - 2.0 * neither * margin
    )
    constant = control_only * margin * complement
    control_cell = (linear + math.sqrt(linear**2 + 8.0 * n * constant)) / (4.0 * n)
    variance = 2.0 * control_cell + margin - margin**2
    return (treatment_only - control_only - n * margin) / math.sqrt(n * variance)


def noninferiority_paired_proportions(
    treatment: ArrayLike,
    control: ArrayLike,
    *,
    margin: float | None,
    alpha: float = NONINFERIORITY_ALPHA,
) -> NonInferiorityResult:
    """One-sided non-inferiority test for paired adverse-event rates (H5).

    ``treatment`` and ``control`` flag the adverse event (e.g. an episode-level violation) on
    the same episodes. H0: rate_treatment - rate_control >= margin against
    H1: rate_treatment - rate_control < margin, rejected at one-sided ``alpha`` when the
    p-value is below it. The p-value is Phi(z) for Tango's (1998) score statistic, whose
    variance uses the maximum-likelihood discordant-cell probabilities restricted to the
    boundary of H0; it remains defined when there are no discordant pairs. ``wald_upper`` is
    the one-sided (1 - alpha) Wald upper bound of the difference, reported for comparison only.
    The margin has no default: it must be justified and frozen beforehand (spec 9.2.6).
    """
    if margin is None:
        raise ValueError(
            "a non-inferiority margin is required; none is assumed (docs/SPECIFICATION.md 9.2.6)"
        )
    if isinstance(margin, bool) or not isinstance(margin, int | float):
        raise TypeError(f"margin must be a number, got {type(margin).__name__}")
    if not 0.0 < margin < 1.0:
        raise ValueError(f"margin must lie in (0, 1), got {margin}")
    if isinstance(alpha, bool) or not isinstance(alpha, int | float) or not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be a number in (0, 0.5), got {alpha!r}")
    adverse_treatment, adverse_control = _paired_flags(treatment, control)
    n = int(adverse_treatment.size)
    treatment_only = int(np.sum(adverse_treatment & ~adverse_control))
    control_only = int(np.sum(~adverse_treatment & adverse_control))
    difference = (treatment_only - control_only) / n
    z = _tango_z(treatment_only, control_only, n, float(margin))
    standard_error = (
        math.sqrt(
            max(treatment_only + control_only - (treatment_only - control_only) ** 2 / n, 0.0)
        )
        / n
    )
    p_value = float(stats.norm.cdf(z))
    return NonInferiorityResult(
        method="tango_score",
        n=n,
        margin=float(margin),
        alpha=float(alpha),
        treatment_rate=float(np.mean(adverse_treatment)),
        control_rate=float(np.mean(adverse_control)),
        difference=difference,
        treatment_only=treatment_only,
        control_only=control_only,
        discordant=treatment_only + control_only,
        z=z,
        p_value=p_value,
        noninferior=p_value < alpha,
        wald_upper=difference + float(stats.norm.ppf(1.0 - alpha)) * standard_error,
    )


@dataclass(frozen=True)
class HolmResult(_Result):
    alpha: float
    p_values: tuple[float, ...]
    adjusted: tuple[float, ...]
    rejected: tuple[bool, ...]


def holm_bonferroni(p_values: ArrayLike, alpha: float = 0.05) -> HolmResult:
    """Holm-Bonferroni step-down adjustment; results keep the input order."""
    raw = _values("p_values", p_values)
    if np.any(raw < 0.0) or np.any(raw > 1.0):
        raise ValueError("p_values must lie in [0, 1]")
    if isinstance(alpha, bool) or not isinstance(alpha, int | float) or not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be a number in (0, 1), got {alpha!r}")
    order = np.argsort(raw, kind="stable")
    scaled = (raw.size - np.arange(raw.size)) * raw[order]
    stepped = np.minimum(np.maximum.accumulate(scaled), 1.0)
    adjusted = np.empty_like(raw)
    adjusted[order] = stepped
    return HolmResult(
        alpha=float(alpha),
        p_values=tuple(float(item) for item in raw),
        adjusted=tuple(float(item) for item in adjusted),
        rejected=tuple(bool(item) for item in adjusted <= alpha),
    )
