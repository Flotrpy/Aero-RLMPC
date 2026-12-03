from __future__ import annotations

import json
import math
import os
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aero_rlmpc.envs import load_env_config
from aero_rlmpc.evaluation.learning import (
    SUMMARY_COLUMNS,
    aggregate_curves,
    curve_summary_table,
    read_learning_curve,
)
from aero_rlmpc.evaluation.manifest import (
    STATUS_COMPLETED,
    cpu_info,
    package_versions,
    read_manifest,
)
from aero_rlmpc.evaluation.runner import read_records
from aero_rlmpc.evaluation.sensitivity import ThresholdSet, frozen_thresholds, rescore_success
from aero_rlmpc.evaluation.statistics import (
    N_BOOTSTRAP,
    N_PERMUTATIONS,
    NONINFERIORITY_ALPHA,
    describe,
    hierarchical_bootstrap,
    holm_bonferroni,
    independent_seed_groups,
    location_shift_test,
    mcnemar_exact,
    mean_difference_test,
    median_difference_test,
    pair_touchdown_conditional,
    paired_bootstrap,
    paired_t_test,
    seed_level_bootstrap,
    seed_paired_comparison,
    trimmed_mean_test,
    wilcoxon_signed_rank,
    wilson_interval,
)
from aero_rlmpc.experiments.config import (
    CONTINUOUS_METRICS,
    CONTROLLERS,
    KIND_ABLATIONS,
    KIND_MAIN,
    KIND_PILOT,
    KIND_SENSITIVITY,
    LEARNED_CONTROLLERS,
    NOMINAL_CONDITION,
    ExperimentConfig,
)
from aero_rlmpc.experiments.layout import (
    EVALUATION_DIR,
    EXPERIMENT_MANIFEST,
    JOB_COMPLETED,
    RUN_NAME,
    RUNS_DIR,
    write_json,
)
from aero_rlmpc.experiments.report import render_report
from aero_rlmpc.utils import ConfigError

if TYPE_CHECKING:
    from aero_rlmpc.experiments.runner import Plan

ANALYSIS_SEED = 20261203
HELD_OUT_SPLITS = ("ood_wind", "ood_atmos", "ood_combined")
H1_SPLITS = ("id_test", "ood_wind")
H4_SPLIT = "id_test"
H5_SPLIT = "id_test"
H4_METRICS = ("terminal_miss", "terminal_speed")
DIAGNOSTIC_METRICS = (
    "residual_mean_throttle",
    "residual_mean_torque",
    "residual_bound_fraction",
    "residual_clip_fraction",
    "fallback_count",
)
SECONDARY_METRICS = (
    "touchdown_miss",
    "touchdown_speed",
    "touchdown_vx",
    "touchdown_vz",
    "touchdown_abs_theta",
    "touchdown_abs_omega",
)
PAIRED_SECONDARY_METRICS = ("touchdown_miss", "touchdown_speed", "touchdown_abs_theta")
PRIMARY_METRICS = ("success", *CONTINUOUS_METRICS)
TIER_ORDER = ("primary", "diagnostic", "secondary")
TIERS: Mapping[str, str] = {
    **dict.fromkeys(PRIMARY_METRICS, "primary"),
    **dict.fromkeys(DIAGNOSTIC_METRICS, "diagnostic"),
    **dict.fromkeys(SECONDARY_METRICS, "secondary"),
}
SUCCESS_COLUMNS = (
    "condition",
    "controller",
    "level",
    "training_seed",
    "split",
    "n_training_seeds",
    "n_episodes",
    "successes",
    "rate",
    "wilson_low",
    "wilson_high",
)
FAILURE_COLUMNS = (
    "condition",
    "controller",
    "split",
    "n_training_seeds",
    "n_episodes",
    "n_pooled_episodes",
    "category",
    "count",
    "fraction",
)
DESCRIPTIVE_COLUMNS = (
    "condition",
    "controller",
    "split",
    "tier",
    "metric",
    "n_training_seeds",
    "n_episodes",
    "n_pooled_episodes",
    "n_valid",
    "n_excluded",
    "mean",
    "sd",
    "median",
    "iqr",
    "seed_mean",
    "seed_sd",
    "seed_ci_low",
    "seed_ci_high",
)
COMPARISON_COLUMNS = (
    "comparison",
    "level",
    "condition",
    "split",
    "metric",
    "tier",
    "procedure",
    "role",
    "estimand",
    "n_training_seeds",
    "n_training_seeds_second",
    "n_episodes",
    "n_pairs",
    "n_excluded_pairs",
    "first_missing_only",
    "second_missing_only",
    "estimate",
    "ci_low",
    "ci_high",
    "p_value",
    "min_attainable_p",
    "zero_fraction",
    "n_tied_abs",
    "skewness",
    "excess_kurtosis",
    "note",
)
PER_SEED_COLUMNS = (
    "condition",
    "controller",
    "reference",
    "training_seed",
    "split",
    "n_training_seeds",
    "n_episodes",
    "controller_only",
    "reference_only",
    "discordant",
    "p_value",
)
HYPOTHESIS_COLUMNS = (
    "hypothesis",
    "test_id",
    "description",
    "confirmatory",
    "level",
    "split",
    "metric",
    "procedure",
    "n_training_seeds",
    "n_training_seeds_second",
    "n_episodes",
    "estimate",
    "ci_low",
    "ci_high",
    "p_value",
    "min_attainable_p",
    "p_for_holm",
    "holm_adjusted",
    "rejected",
    "status",
    "note",
)
EFFICIENCY_COLUMNS = (
    "condition",
    "controller",
    "n_training_seeds",
    "n_episodes",
    "status",
    *SUMMARY_COLUMNS,
)
CURVE_TABLE_COLUMNS = (
    "condition",
    "controller",
    "n_training_seeds",
    "n_episodes",
    "timesteps",
    "mean",
    "sd",
    "ci_low",
    "ci_high",
)
COMPUTE_COLUMNS = (
    "kind",
    "condition",
    "controller",
    "training_seed",
    "split",
    "n_training_seeds",
    "n_episodes",
    "status",
    "steps",
    "wall_seconds",
    "wall_includes_resumes",
    "cpu_hours",
    "step_time_mean_ms",
    "step_time_p95_ms",
    "solve_time_mean_ms",
    "solve_time_p95_ms",
    "fallback_count_mean",
)
SELECTION_COLUMNS = (
    "rho_beta",
    "condition",
    "n_training_seeds",
    "n_episodes",
    "success_rate",
    "wilson_low",
    "wilson_high",
    "within_tie_band",
    "selected",
)
EFFECT_COLUMNS = (
    "condition",
    "factor",
    "level",
    "controller",
    "split",
    "metric",
    "n_training_seeds",
    "n_training_seeds_nominal",
    "n_episodes",
    "procedure",
    "estimate",
    "ci_low",
    "ci_high",
    "p_value",
    "note",
)
THRESHOLD_COLUMNS = (
    "controller",
    "split",
    "v_soft",
    "d_pad",
    "tilt",
    "rate",
    "n_training_seeds",
    "n_episodes",
    "success_rate",
    "seed_sd",
    "rank",
)
SWEEP_COLUMNS = (
    "condition",
    "factor",
    "level",
    "controller",
    "split",
    "n_training_seeds",
    "n_episodes",
    "success_rate",
    "success_seed_sd",
    "terminal_miss_mean",
    "terminal_speed_mean",
    "success_change_vs_nominal",
)
Key = tuple[str, str, int | None, str]


@dataclass(frozen=True)
class AnalysisSettings:
    n_bootstrap: int = N_BOOTSTRAP
    n_permutations: int = N_PERMUTATIONS
    seed: int = ANALYSIS_SEED

    def __post_init__(self) -> None:
        for name in ("n_bootstrap", "n_permutations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")

    def rng(self, *label: object) -> np.random.Generator:
        digest = zlib.crc32("|".join(str(item) for item in label).encode("utf-8"))
        return np.random.default_rng(np.random.SeedSequence([self.seed, digest]))


@dataclass(frozen=True)
class RunInfo:
    condition: str
    controller: str
    training_seed: int
    status: str
    steps_completed: int
    resumes: int
    started_utc: str
    ended_utc: str | None
    curve: pd.DataFrame | None


@dataclass
class Results:
    config: ExperimentConfig
    root: Path
    conditions: tuple[str, ...]
    frames: dict[Key, pd.DataFrame] = field(default_factory=dict)
    runs: list[RunInfo] = field(default_factory=list)
    meta: dict[Key, dict[str, Any]] = field(default_factory=dict)

    def controllers(self, condition: str) -> list[str]:
        present = {key[1] for key in self.frames if key[0] == condition}
        return [name for name in CONTROLLERS if name in present]

    def splits(self, condition: str, controller: str) -> list[str]:
        present = {key[3] for key in self.frames if key[:2] == (condition, controller)}
        return [name for name in self.config.evaluation.splits if name in present]

    def seeds(self, condition: str, controller: str, split: str) -> list[int]:
        found = {
            key[2]
            for key in self.frames
            if key[0] == condition and key[1] == controller and key[3] == split
        }
        return sorted(seed for seed in found if seed is not None)

    def has(self, condition: str, controller: str, split: str) -> bool:
        return (condition, controller, None, split) in self.frames or bool(
            self.seeds(condition, controller, split)
        )

    def policies(self, condition: str, controller: str, split: str) -> list[pd.DataFrame]:
        if controller in LEARNED_CONTROLLERS:
            return [
                self.frames[(condition, controller, seed, split)]
                for seed in self.seeds(condition, controller, split)
            ]
        return [self.frames[(condition, controller, None, split)]]

    def n_seeds(self, condition: str, controller: str, split: str) -> int:
        return len(self.seeds(condition, controller, split))

    def n_episodes(self, condition: str, controller: str, split: str) -> int:
        return len(self.policies(condition, controller, split)[0])

    def matrix(
        self, condition: str, controller: str, split: str, column: str
    ) -> NDArray[np.float64]:
        frames = self.policies(condition, controller, split)
        reference = frames[0]["episode_seed"].to_numpy()
        for frame in frames[1:]:
            if not np.array_equal(frame["episode_seed"].to_numpy(), reference):
                raise ValueError(f"{condition}/{controller}/{split}: seeds differ in episode sets")
        return np.stack([frame[column].to_numpy(dtype=np.float64) for frame in frames])

    def vector(
        self, condition: str, controller: str, split: str, column: str
    ) -> NDArray[np.float64]:
        return self.matrix(condition, controller, split, column)[0]


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def load_frames(root: Path) -> tuple[dict[Key, pd.DataFrame], dict[Key, dict[str, Any]]]:
    frames: dict[Key, pd.DataFrame] = {}
    metas: dict[Key, dict[str, Any]] = {}
    suffix = ".meta.json"
    for path in sorted((root / EVALUATION_DIR).glob(f"*/*{suffix}")):
        meta = _read_json(path)
        if meta.get("status") != JOB_COMPLETED:
            continue
        key = (meta["condition"], meta["controller"], meta["training_seed"], meta["split"])
        frame = read_records(path.with_name(path.name[: -len(suffix)] + ".csv"))
        frames[key] = frame.sort_values("episode_seed").reset_index(drop=True)
        metas[key] = meta
    return frames, metas


def load_runs(root: Path) -> list[RunInfo]:
    runs: list[RunInfo] = []
    for condition_dir in sorted((root / RUNS_DIR).glob("*")):
        for run_dir in sorted(condition_dir.glob("*")):
            match = RUN_NAME.fullmatch(run_dir.name)
            if not match:
                continue
            try:
                manifest = read_manifest(run_dir)
            except ConfigError:
                continue
            curve_path = run_dir / "learning_curve.csv"
            runs.append(
                RunInfo(
                    condition=condition_dir.name,
                    controller=match.group(1),
                    training_seed=manifest.training_seed,
                    status=manifest.status,
                    steps_completed=manifest.steps_completed,
                    resumes=manifest.resumes,
                    started_utc=manifest.started_utc,
                    ended_utc=manifest.ended_utc,
                    curve=read_learning_curve(curve_path) if curve_path.is_file() else None,
                )
            )
    return runs


def load_results(config: ExperimentConfig, root: str | os.PathLike[str], plan: Plan) -> Results:
    base = Path(root)
    frames, metas = load_frames(base)
    names = tuple(item.name for item in plan.conditions)
    return Results(config, base, names, frames, load_runs(base), metas)


def _blank(columns: Sequence[str]) -> dict[str, Any]:
    return dict.fromkeys(columns)


def _table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [{name: row.get(name) for name in columns} for row in rows], columns=list(columns)
    )


def _order(results: Results, controller: str, split: str, condition: str) -> tuple[int, int, int]:
    splits = list(results.config.evaluation.splits)
    return (
        results.conditions.index(condition),
        CONTROLLERS.index(controller),
        splits.index(split),
    )


def groups(results: Results) -> list[tuple[str, str, str]]:
    found = {(key[0], key[1], key[3]) for key in results.frames}
    return sorted(found, key=lambda item: _order(results, item[1], item[2], item[0]))


def success_table(results: Results) -> pd.DataFrame:
    rows = []
    ordered = sorted(
        results.frames,
        key=lambda key: (
            *_order(results, key[1], key[3], key[0]),
            -1 if key[2] is None else key[2],
        ),
    )
    for condition, controller, seed, split in ordered:
        frame = results.frames[(condition, controller, seed, split)]
        interval = wilson_interval(int(frame["success"].sum()), len(frame))
        rows.append(
            {
                "condition": condition,
                "controller": controller,
                "level": "episode" if seed is None else "seed",
                "training_seed": seed,
                "split": split,
                "n_training_seeds": results.n_seeds(condition, controller, split),
                "n_episodes": len(frame),
                "successes": interval.successes,
                "rate": interval.estimate,
                "wilson_low": interval.low,
                "wilson_high": interval.high,
            }
        )
    return _table(rows, SUCCESS_COLUMNS)


def failure_table(results: Results) -> pd.DataFrame:
    rows = []
    for condition, controller, split in groups(results):
        pooled = pd.concat(results.policies(condition, controller, split))
        counts = pooled["failure_category"].value_counts().sort_index()
        for category, count in counts.items():
            rows.append(
                {
                    "condition": condition,
                    "controller": controller,
                    "split": split,
                    "n_training_seeds": results.n_seeds(condition, controller, split),
                    "n_episodes": results.n_episodes(condition, controller, split),
                    "n_pooled_episodes": len(pooled),
                    "category": category,
                    "count": int(count),
                    "fraction": int(count) / len(pooled),
                }
            )
    return _table(rows, FAILURE_COLUMNS)


def _metric_values(frame: pd.DataFrame, metric: str) -> NDArray[np.float64]:
    values = frame[metric].to_numpy(dtype=np.float64)
    return values[~np.isnan(values)]


def descriptive_table(results: Results, settings: AnalysisSettings) -> pd.DataFrame:
    rows = []
    for condition, controller, split in groups(results):
        policies = results.policies(condition, controller, split)
        learned = controller in LEARNED_CONTROLLERS
        for metric, tier in TIERS.items():
            per_policy = [_metric_values(frame, metric) for frame in policies]
            pooled = np.concatenate(per_policy)
            if pooled.size == 0 and tier == "diagnostic":
                continue
            row = _blank(DESCRIPTIVE_COLUMNS)
            expected = sum(len(frame) for frame in policies)
            row.update(
                condition=condition,
                controller=controller,
                split=split,
                tier=tier,
                metric=metric,
                n_training_seeds=len(policies) if learned else 0,
                n_episodes=len(policies[0]),
                n_pooled_episodes=expected,
                n_valid=int(pooled.size),
                n_excluded=expected - int(pooled.size),
            )
            if pooled.size:
                summary = describe(pooled)
                row.update(mean=summary.mean, sd=summary.sd, median=summary.median, iqr=summary.iqr)
            seed_means = [float(np.mean(values)) for values in per_policy if values.size]
            if learned and seed_means:
                bootstrap = seed_level_bootstrap(
                    {split: seed_means},
                    settings.rng("descriptive", condition, controller, split, metric),
                    n_bootstrap=settings.n_bootstrap,
                )
                row.update(
                    seed_mean=float(np.mean(seed_means)),
                    seed_sd=float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else math.nan,
                    seed_ci_low=bootstrap.mean_low,
                    seed_ci_high=bootstrap.mean_high,
                )
            rows.append(row)
    table = _table(rows, DESCRIPTIVE_COLUMNS)
    rank = table["tier"].map(TIER_ORDER.index)
    return (
        table.assign(_rank=rank)
        .sort_values("_rank", kind="stable")
        .drop(columns="_rank")
        .reset_index(drop=True)
    )


def _profile_fields(profile: Any) -> dict[str, Any]:
    return {
        "zero_fraction": profile.zero_fraction,
        "n_tied_abs": profile.n_tied_abs,
        "skewness": profile.skewness,
        "excess_kurtosis": profile.excess_kurtosis,
    }


def _comparison_row(**fields: Any) -> dict[str, Any]:
    row = _blank(COMPARISON_COLUMNS)
    row.update(fields)
    return row


def paired_rows(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    estimand: str,
    settings: AnalysisSettings,
    label: str,
    base: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Episode-level paired comparison following the pre-specified estimand (spec 9.2.5)."""
    rows: list[dict[str, Any]] = []

    def add(procedure: str, role: str, values: Sequence[float], profile: Any, **extra: Any) -> None:
        estimate, low, high, p_value = values
        rows.append(
            _comparison_row(
                **base,
                procedure=procedure,
                role=role,
                estimand=estimand,
                n_pairs=len(first),
                estimate=estimate,
                ci_low=low,
                ci_high=high,
                p_value=p_value,
                **_profile_fields(profile),
                **extra,
            )
        )

    nan = math.nan
    mean = mean_difference_test(
        first,
        second,
        settings.rng(label, "mean"),
        n_bootstrap=settings.n_bootstrap,
        n_permutations=settings.n_permutations,
    )
    mean_values = (mean.mean_difference, mean.ci_low, mean.ci_high, mean.p_value)
    differences = first - second
    wilcoxon = wilcoxon_signed_rank(differences, "pratt")
    if estimand == "mean":
        add("sign_flip_permutation_of_mean", "primary", mean_values, mean.profile)
        if len(first) >= 2:
            t = paired_t_test(first, second)
            add(
                "paired_t_test",
                "sensitivity",
                (t.mean_difference, t.ci_low, t.ci_high, t.p_value),
                t.profile,
            )
        add(
            "wilcoxon_signed_rank_pratt",
            "sensitivity",
            (nan, nan, nan, wilcoxon.p_value),
            mean.profile,
        )
        trimmed = trimmed_mean_test(
            first,
            second,
            settings.rng(label, "trimmed"),
            n_bootstrap=settings.n_bootstrap,
            n_permutations=settings.n_permutations,
        )
        add(
            "trimmed_mean_sign_flip_permutation",
            "sensitivity",
            (trimmed.trimmed_mean_difference, trimmed.ci_low, trimmed.ci_high, trimmed.p_value),
            trimmed.profile,
        )
        return rows
    sign = median_difference_test(first, second)
    sign_values = (sign.median_difference, sign.ci_low, sign.ci_high, sign.p_value)
    if estimand == "location":
        location = location_shift_test(first, second)
        shift = location.hodges_lehmann
        add(
            "wilcoxon_signed_rank_pratt",
            "primary",
            (shift.estimate, shift.ci_low, shift.ci_high, location.wilcoxon_pratt.p_value),
            location.profile,
            note=f"rank_biserial={location.rank_biserial:.4f}",
        )
        add("sign_test", "sensitivity", sign_values, sign.profile)
        add("sign_flip_permutation_of_mean", "sensitivity", mean_values, mean.profile)
        return rows
    add("sign_test", "primary", sign_values, sign.profile)
    add(
        "wilcoxon_signed_rank_pratt", "sensitivity", (nan, nan, nan, wilcoxon.p_value), sign.profile
    )
    return rows


def _base(
    comparison: str, level: str, condition: str, split: str, metric: str, **extra: Any
) -> dict[str, Any]:
    return {
        "comparison": comparison,
        "level": level,
        "condition": condition,
        "split": split,
        "metric": metric,
        "tier": TIERS[metric],
        **extra,
    }


def episode_comparison_rows(
    results: Results, condition: str, settings: AnalysisSettings
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    shared = [
        split
        for split in results.splits(condition, "baseline")
        if split in results.splits(condition, "mpc")
    ]
    for split in shared:
        episodes = results.n_episodes(condition, "baseline", split)
        counts = {"n_training_seeds": 0, "n_training_seeds_second": 0, "n_episodes": episodes}
        label = f"c1_vs_c2|{condition}|{split}"
        c1_success = results.vector(condition, "baseline", split, "success")
        c2_success = results.vector(condition, "mpc", split, "success")
        test = mcnemar_exact(c1_success, c2_success)
        interval = paired_bootstrap(
            c1_success, c2_success, settings.rng(label, "success"), n_bootstrap=settings.n_bootstrap
        )
        rows.append(
            _comparison_row(
                **_base("baseline_vs_mpc", "L2", condition, split, "success", **counts),
                procedure="mcnemar_exact",
                role="primary",
                estimand="proportion",
                n_pairs=episodes,
                estimate=interval.difference,
                ci_low=interval.difference_low,
                ci_high=interval.difference_high,
                p_value=test.p_value,
                note=(
                    f"discordant={test.discordant}; baseline_only={test.first_only}; "
                    f"mpc_only={test.second_only}"
                ),
            )
        )
        for metric in CONTINUOUS_METRICS:
            rows.extend(
                paired_rows(
                    results.vector(condition, "baseline", split, metric),
                    results.vector(condition, "mpc", split, metric),
                    results.config.analysis.estimand(metric),
                    settings,
                    f"{label}|{metric}",
                    _base("baseline_vs_mpc", "L2", condition, split, metric, **counts),
                )
            )
        for metric in PAIRED_SECONDARY_METRICS:
            first, second, pairing = pair_touchdown_conditional(
                results.vector(condition, "baseline", split, metric),
                results.vector(condition, "mpc", split, metric),
            )
            row = _comparison_row(
                **_base("baseline_vs_mpc", "L2", condition, split, metric, **counts),
                procedure="sign_flip_permutation_of_mean",
                role="secondary",
                estimand="mean",
                n_pairs=pairing.n_both,
                n_excluded_pairs=pairing.n_excluded,
                first_missing_only=pairing.first_missing_only,
                second_missing_only=pairing.second_missing_only,
                note="conditional on both controllers touching down; possible selection bias",
            )
            if pairing.n_both:
                test = mean_difference_test(
                    first,
                    second,
                    settings.rng(label, metric, "secondary"),
                    n_bootstrap=settings.n_bootstrap,
                    n_permutations=settings.n_permutations,
                )
                row.update(
                    estimate=test.mean_difference,
                    ci_low=test.ci_low,
                    ci_high=test.ci_high,
                    p_value=test.p_value,
                    **_profile_fields(test.profile),
                )
            rows.append(row)
    return rows


def seed_rows(
    matrix: NDArray[np.float64],
    reference: NDArray[np.float64],
    settings: AnalysisSettings,
    label: str,
    base: Mapping[str, Any],
) -> list[dict[str, Any]]:
    per_seed = np.mean(matrix, axis=1)
    outcome = seed_paired_comparison(
        per_seed,
        float(np.mean(reference)),
        settings.rng(label, "seed"),
        n_bootstrap=settings.n_bootstrap,
        n_permutations=settings.n_permutations,
    )
    common = {**base, "estimand": "mean", "n_pairs": int(per_seed.size)}
    hierarchical = hierarchical_bootstrap(
        matrix, reference, settings.rng(label, "hierarchical"), n_bootstrap=settings.n_bootstrap
    )
    return [
        _comparison_row(
            **common,
            procedure="seed_sign_flip_permutation",
            role="primary",
            estimate=outcome.mean_difference,
            ci_low=outcome.ci_low,
            ci_high=outcome.ci_high,
            p_value=outcome.sign_flip_p_value,
            min_attainable_p=outcome.min_attainable_p,
            **_profile_fields(outcome.profile),
        ),
        _comparison_row(
            **common,
            procedure="wilcoxon_signed_rank_pratt_across_seeds",
            role="sensitivity",
            p_value=outcome.wilcoxon_pratt.p_value,
            min_attainable_p=outcome.min_attainable_p,
        ),
        _comparison_row(
            **common,
            procedure="two_stage_hierarchical_bootstrap",
            role="sensitivity",
            estimate=hierarchical.difference,
            ci_low=hierarchical.ci_low,
            ci_high=hierarchical.ci_high,
            note="seeds then episodes resampled; a sensitivity analysis, not a conservative bound",
        ),
    ]


def independent_rows(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    settings: AnalysisSettings,
    label: str,
    base: Mapping[str, Any],
) -> list[dict[str, Any]]:
    first_means, second_means = np.mean(first, axis=1), np.mean(second, axis=1)
    outcome = independent_seed_groups(
        first_means,
        second_means,
        settings.rng(label, "groups"),
        n_bootstrap=settings.n_bootstrap,
    )
    hierarchical = hierarchical_bootstrap(
        first, second, settings.rng(label, "hierarchical"), n_bootstrap=settings.n_bootstrap
    )
    common = {
        **base,
        "estimand": "mean",
        "n_training_seeds": outcome.n_first,
        "n_training_seeds_second": outcome.n_second,
        "min_attainable_p": outcome.min_attainable_p,
    }
    return [
        _comparison_row(
            **common,
            procedure="mann_whitney_u_across_seeds",
            role="primary",
            estimate=outcome.difference,
            ci_low=outcome.ci_low,
            ci_high=outcome.ci_high,
            p_value=outcome.mann_whitney_p_value,
        ),
        _comparison_row(
            **common,
            procedure="welch_t_across_seeds",
            role="sensitivity",
            estimate=outcome.difference,
            p_value=outcome.welch_p_value,
        ),
        _comparison_row(
            **common,
            procedure="two_stage_hierarchical_bootstrap",
            role="sensitivity",
            estimate=hierarchical.difference,
            ci_low=hierarchical.ci_low,
            ci_high=hierarchical.ci_high,
            note="seeds then episodes resampled; a sensitivity analysis, not a conservative bound",
        ),
    ]


def learned_comparison_rows(
    results: Results, condition: str, settings: AnalysisSettings
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    present = results.controllers(condition)
    for learned in LEARNED_CONTROLLERS:
        for reference in ("mpc", "baseline"):
            if learned not in present or reference not in present:
                continue
            for split in results.splits(condition, learned):
                if not results.has(condition, reference, split):
                    continue
                for metric in PRIMARY_METRICS:
                    base = _base(
                        f"{learned}_vs_{reference}",
                        "L1",
                        condition,
                        split,
                        metric,
                        n_training_seeds=results.n_seeds(condition, learned, split),
                        n_training_seeds_second=0,
                        n_episodes=results.n_episodes(condition, learned, split),
                    )
                    rows.extend(
                        seed_rows(
                            results.matrix(condition, learned, split, metric),
                            results.vector(condition, reference, split, metric),
                            settings,
                            f"{learned}_vs_{reference}|{condition}|{split}|{metric}",
                            base,
                        )
                    )
    if "hybrid" in present and "ppo" in present:
        for split in results.splits(condition, "hybrid"):
            enough = min(
                results.n_seeds(condition, "hybrid", split),
                results.n_seeds(condition, "ppo", split),
            )
            if not results.has(condition, "ppo", split):
                continue
            if enough < 2:
                rows.append(
                    _comparison_row(
                        **_base("hybrid_vs_ppo", "L1", condition, split, "success"),
                        note="independent seed groups need at least 2 training seeds each",
                    )
                )
                continue
            for metric in PRIMARY_METRICS:
                base = _base(
                    "hybrid_vs_ppo",
                    "L1",
                    condition,
                    split,
                    metric,
                    n_episodes=results.n_episodes(condition, "hybrid", split),
                )
                rows.extend(
                    independent_rows(
                        results.matrix(condition, "hybrid", split, metric),
                        results.matrix(condition, "ppo", split, metric),
                        settings,
                        f"hybrid_vs_ppo|{condition}|{split}|{metric}",
                        base,
                    )
                )
    return rows


def comparison_table(results: Results, settings: AnalysisSettings) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in results.conditions:
        present = results.controllers(condition)
        if "baseline" in present and "mpc" in present:
            rows.extend(episode_comparison_rows(results, condition, settings))
        rows.extend(learned_comparison_rows(results, condition, settings))
    return _table(rows, COMPARISON_COLUMNS)


def per_seed_table(results: Results) -> pd.DataFrame:
    rows = []
    for condition in results.conditions:
        for learned in LEARNED_CONTROLLERS:
            for reference in ("mpc", "baseline"):
                for split in results.splits(condition, learned):
                    if not results.has(condition, reference, split):
                        continue
                    ref = results.vector(condition, reference, split, "success")
                    for seed in results.seeds(condition, learned, split):
                        frame = results.frames[(condition, learned, seed, split)]
                        test = mcnemar_exact(frame["success"].to_numpy(), ref)
                        rows.append(
                            {
                                "condition": condition,
                                "controller": learned,
                                "reference": reference,
                                "training_seed": seed,
                                "split": split,
                                "n_training_seeds": results.n_seeds(condition, learned, split),
                                "n_episodes": len(frame),
                                "controller_only": test.first_only,
                                "reference_only": test.second_only,
                                "discordant": test.discordant,
                                "p_value": test.p_value,
                            }
                        )
    return _table(rows, PER_SEED_COLUMNS)


def learning_tables(
    results: Results, settings: AnalysisSettings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold = results.config.analysis.success_threshold
    efficiency: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for condition in results.conditions:
        for controller in LEARNED_CONTROLLERS:
            runs = [
                run
                for run in results.runs
                if run.condition == condition
                and run.controller == controller
                and run.curve is not None
            ]
            if not runs:
                continue
            status = {run.training_seed: run.status for run in runs}
            episodes = int(runs[0].curve["episodes"].iloc[-1])  # type: ignore[union-attr]
            curves_by_seed = {run.training_seed: run.curve for run in runs}
            table = curve_summary_table(curves_by_seed, threshold)  # type: ignore[arg-type]
            for row in table.to_dict("records"):
                efficiency.append(
                    {
                        "condition": condition,
                        "controller": controller,
                        "n_training_seeds": len(runs),
                        "n_episodes": episodes,
                        "status": status[row["training_seed"]],
                        **row,
                    }
                )
            complete = {
                run.training_seed: run.curve for run in runs if run.status == STATUS_COMPLETED
            }
            if complete:
                aggregate = aggregate_curves(
                    complete,  # type: ignore[arg-type]
                    settings.rng("curve", condition, controller),
                    n_bootstrap=settings.n_bootstrap,
                )
                for row in aggregate.to_dict("records"):
                    curves.append(
                        {
                            "condition": condition,
                            "controller": controller,
                            "n_training_seeds": len(complete),
                            "n_episodes": episodes,
                            **{
                                key: row[key]
                                for key in ("timesteps", "mean", "sd", "ci_low", "ci_high")
                            },
                        }
                    )
    return _table(efficiency, EFFICIENCY_COLUMNS), _table(curves, CURVE_TABLE_COLUMNS)


@dataclass(frozen=True)
class _Row:
    hypothesis: str
    test_id: str
    description: str
    confirmatory: bool
    level: str
    split: str | None
    metric: str
    procedure: str = ""
    values: Mapping[str, Any] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        row = _blank(HYPOTHESIS_COLUMNS)
        row.update(
            hypothesis=self.hypothesis,
            test_id=self.test_id,
            description=self.description,
            confirmatory=self.confirmatory,
            level=self.level,
            split=self.split,
            metric=self.metric,
            procedure=self.procedure,
            status="ok",
        )
        row.update(self.values)
        return row


def _not_run(spec: _Row, reason: str) -> dict[str, Any]:
    return {**spec.to_mapping(), "status": f"not_run: {reason}"}


def _seed_vs_reference(
    spec: _Row,
    per_seed: NDArray[np.float64],
    reference: float,
    episodes: int,
    settings: AnalysisSettings,
) -> dict[str, Any]:
    outcome = seed_paired_comparison(
        per_seed,
        reference,
        settings.rng(spec.test_id),
        n_bootstrap=settings.n_bootstrap,
        n_permutations=settings.n_permutations,
    )
    return {
        **spec.to_mapping(),
        "procedure": "seed_sign_flip_permutation",
        "n_training_seeds": outcome.n_seeds,
        "n_training_seeds_second": 0,
        "n_episodes": episodes,
        "estimate": outcome.mean_difference,
        "ci_low": outcome.ci_low,
        "ci_high": outcome.ci_high,
        "p_value": outcome.sign_flip_p_value,
        "min_attainable_p": outcome.min_attainable_p,
        "p_for_holm": outcome.sign_flip_p_value if spec.confirmatory else None,
    }


def _independent(
    spec: _Row,
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    episodes: int,
    settings: AnalysisSettings,
) -> dict[str, Any]:
    if min(first.size, second.size) < 2:
        return _not_run(spec, "independent seed groups need at least 2 training seeds each")
    outcome = independent_seed_groups(
        first, second, settings.rng(spec.test_id), n_bootstrap=settings.n_bootstrap
    )
    if np.ptp(np.concatenate([first, second])) == 0.0 or math.isnan(outcome.mann_whitney_p_value):
        return _not_run(spec, "the rank test is undefined because all seed values are identical")
    return {
        **spec.to_mapping(),
        "procedure": "mann_whitney_u_across_seeds",
        "n_training_seeds": outcome.n_first,
        "n_training_seeds_second": outcome.n_second,
        "n_episodes": episodes,
        "estimate": outcome.difference,
        "ci_low": outcome.ci_low,
        "ci_high": outcome.ci_high,
        "p_value": outcome.mann_whitney_p_value,
        "min_attainable_p": outcome.min_attainable_p,
        "p_for_holm": outcome.mann_whitney_p_value if spec.confirmatory else None,
        "note": f"Welch t-test p={outcome.welch_p_value:.4g} reported as a sensitivity check",
    }


def _per_seed(
    results: Results,
    condition: str,
    controller: str,
    split: str,
    column: str,
    reduce: Callable[[NDArray[np.float64]], float],
) -> NDArray[np.float64]:
    matrix = results.matrix(condition, controller, split, column)
    return np.array(
        [reduce(row[~np.isnan(row)]) if np.any(~np.isnan(row)) else math.nan for row in matrix]
    )


def _sd(values: NDArray[np.float64]) -> float:
    return float(np.std(values, ddof=1)) if values.size > 1 else math.nan


def _iqr(values: NDArray[np.float64]) -> float:
    q1, q3 = np.percentile(values, [25, 75])
    return float(q3 - q1)


def _held_out(results: Results, condition: str, controllers: Sequence[str]) -> list[str]:
    return [
        split
        for split in HELD_OUT_SPLITS
        if all(results.has(condition, name, split) for name in controllers)
    ]


def _degradation(
    results: Results, condition: str, controller: str, column: str, how: Callable[..., float]
) -> NDArray[np.float64]:
    held = _held_out(results, condition, (controller,))
    id_values = _per_seed(results, condition, controller, "id_test", column, how)
    out_values = np.mean(
        [_per_seed(results, condition, controller, split, column, how) for split in held], axis=0
    )
    return id_values - out_values


def hypothesis_table(
    results: Results, efficiency: pd.DataFrame, settings: AnalysisSettings
) -> pd.DataFrame:
    config = results.config
    condition = NOMINAL_CONDITION
    present = results.controllers(condition)
    rows: list[dict[str, Any]] = []
    margin = config.analysis.non_inferiority

    def ready(*names: str, split: str | None = None) -> str | None:
        for name in names:
            if name not in present:
                return f"controller {name} was not evaluated"
            if split is not None and not results.has(condition, name, split):
                return f"controller {name} has no {split} episodes"
        return None

    for split in H1_SPLITS:
        spec = _Row(
            "H1",
            f"H1:{split}",
            "Hybrid and MPC-inspired success rates differ",
            True,
            "L1",
            split,
            "success",
        )
        reason = ready("hybrid", "mpc", split=split)
        if reason:
            rows.append(_not_run(spec, reason))
            continue
        rows.append(
            _seed_vs_reference(
                spec,
                np.mean(results.matrix(condition, "hybrid", split, "success"), axis=1),
                float(np.mean(results.vector(condition, "mpc", split, "success"))),
                results.n_episodes(condition, "hybrid", split),
                settings,
            )
        )
    spec = _Row(
        "H2",
        "H2",
        "Hybrid and PPO differ in the ID-to-held-out drop of the success rate",
        True,
        "L1",
        "id_test vs held-out",
        "success_degradation",
    )
    reason = ready("hybrid", "ppo", split="id_test")
    held = _held_out(results, condition, ("hybrid", "ppo")) if reason is None else []
    if reason is None and not held:
        reason = "no held-out split was evaluated for both controllers"
    if reason:
        rows.append(_not_run(spec, reason))
    else:
        rows.append(
            _independent(
                spec,
                _degradation(results, condition, "hybrid", "success", np.mean),
                _degradation(results, condition, "ppo", "success", np.mean),
                results.n_episodes(condition, "hybrid", "id_test"),
                settings,
            )
        )
        secondary = _Row(
            "H2",
            "H2s",
            "Secondary: ID-to-held-out change of the touchdown miss (conditional on touchdown)",
            False,
            "L1",
            "id_test vs held-out",
            "touchdown_miss_degradation",
        )
        first = _degradation(results, condition, "hybrid", "touchdown_miss", np.mean)
        second = _degradation(results, condition, "ppo", "touchdown_miss", np.mean)
        rows.append(
            _independent(
                secondary,
                first[~np.isnan(first)],
                second[~np.isnan(second)],
                results.n_episodes(condition, "hybrid", "id_test"),
                settings,
            )
        )
    learned = efficiency[
        (efficiency["condition"] == condition) & (efficiency["status"] == STATUS_COMPLETED)
    ]
    episodes = int(learned["n_episodes"].iloc[0]) if len(learned) else 0
    for column, text in (
        (
            "steps_to_threshold",
            "Hybrid and PPO differ in environment steps to the success threshold",
        ),
        ("auc", "Hybrid and PPO differ in learning-curve AUC"),
    ):
        spec = _Row("H3", f"H3:{column}", text, True, "L1", "validation", column)
        values = {
            name: _curve_values(learned[learned["controller"] == name], column)
            for name in ("hybrid", "ppo")
        }
        row = _independent(spec, values["hybrid"][0], values["ppo"][0], episodes, settings)
        if row["status"] == "ok" and column == "steps_to_threshold":
            row["note"] += (
                f"; censored seeds: hybrid {values['hybrid'][1]}, ppo {values['ppo'][1]}; a seed "
                "that never reached the threshold counts as the budget plus one evaluation interval"
            )
        rows.append(row)
    for metric in H4_METRICS:
        for name, how in (("sd", _sd), ("iqr", _iqr)):
            spec = _Row(
                "H4",
                f"H4:{metric}.{name}",
                f"Hybrid and MPC-inspired differ in the {name.upper()} of {metric} over episodes",
                True,
                "L1",
                H4_SPLIT,
                f"{metric}.{name}",
            )
            reason = ready("hybrid", "mpc", split=H4_SPLIT)
            if reason:
                rows.append(_not_run(spec, reason))
                continue
            per_seed = _per_seed(results, condition, "hybrid", H4_SPLIT, metric, how)
            reference = how(results.vector(condition, "mpc", H4_SPLIT, metric))
            if np.any(np.isnan(per_seed)) or math.isnan(reference):
                rows.append(_not_run(spec, "a spread needs at least 2 episodes"))
                continue
            rows.append(
                _seed_vs_reference(
                    spec,
                    per_seed,
                    reference,
                    results.n_episodes(condition, "hybrid", H4_SPLIT),
                    settings,
                )
            )
    rows.append(_h5_row(results, margin, ready, settings))
    return _with_holm(rows)


def _curve_values(table: pd.DataFrame, column: str) -> tuple[NDArray[np.float64], int]:
    values = table[column].to_numpy(dtype=np.float64)
    if column != "steps_to_threshold":
        return values, 0
    never = np.isnan(values)
    interval = table["final_step"].to_numpy() / np.maximum(table["n_evaluations"].to_numpy() - 1, 1)
    return np.where(never, table["final_step"].to_numpy() + interval, values), int(np.sum(never))


def _h5_row(
    results: Results,
    margin: Any,
    ready: Callable[..., str | None],
    settings: AnalysisSettings,
) -> dict[str, Any]:
    condition = NOMINAL_CONDITION
    spec = _Row(
        "H5",
        "H5",
        "Hybrid violation rate is not worse than MPC-inspired by more than the margin",
        margin is not None,
        "L1",
        H5_SPLIT,
        "violation_rate",
    )
    reason = ready("hybrid", "mpc", split=H5_SPLIT)
    if reason:
        return _not_run(spec, reason)
    flags = results.matrix(condition, "hybrid", H5_SPLIT, "soft_violation_fraction") > 0.0
    rates = np.mean(flags, axis=1)
    reference = float(
        np.mean(results.vector(condition, "mpc", H5_SPLIT, "soft_violation_fraction") > 0.0)
    )
    episodes = results.n_episodes(condition, "hybrid", H5_SPLIT)
    if margin is None:
        row = _seed_vs_reference(spec, rates, reference, episodes, settings)
        row.update(
            status="descriptive",
            p_value=None,
            p_for_holm=None,
            procedure="seed_level_difference_with_bootstrap_interval",
            note=(
                "reported descriptively: no non-inferiority margin was justified and frozen "
                "(spec 9.2.6); the interval is the seed-level bootstrap interval"
            ),
        )
        return row
    outcome = seed_paired_comparison(
        rates,
        reference + margin.margin,
        settings.rng(spec.test_id),
        n_bootstrap=settings.n_bootstrap,
        n_permutations=settings.n_permutations,
    )
    shifted = outcome.mean_difference
    one_sided = (
        outcome.sign_flip_p_value / 2.0 if shifted < 0.0 else 1.0 - outcome.sign_flip_p_value / 2.0
    )
    row = spec.to_mapping()
    row.update(
        procedure="seed_level_noninferiority_sign_flip",
        n_training_seeds=outcome.n_seeds,
        n_training_seeds_second=0,
        n_episodes=episodes,
        estimate=shifted + margin.margin,
        ci_low=outcome.ci_low + margin.margin,
        ci_high=outcome.ci_high + margin.margin,
        p_value=one_sided,
        min_attainable_p=outcome.min_attainable_p / 2.0,
        p_for_holm=min(1.0, 2.0 * one_sided),
        note=(
            f"margin {margin.margin} ({margin.justification}); one-sided p of the seed-level "
            "sign-flip "
            f"test of the difference shifted by the margin, noninferior at {NONINFERIORITY_ALPHA}: "
            f"{one_sided < NONINFERIORITY_ALPHA}; the Holm input is the one-sided p doubled"
        ),
    )
    return row


def _with_holm(rows: list[dict[str, Any]]) -> pd.DataFrame:
    table = _table(rows, HYPOTHESIS_COLUMNS)
    tested = [
        index
        for index, row in enumerate(rows)
        if row["confirmatory"] and row["status"] == "ok" and row["p_for_holm"] is not None
    ]
    if tested:
        outcome = holm_bonferroni([rows[index]["p_for_holm"] for index in tested])
        table["holm_adjusted"] = table["holm_adjusted"].astype("object")
        table["rejected"] = table["rejected"].astype("object")
        for index, adjusted, rejected in zip(
            tested, outcome.adjusted, outcome.rejected, strict=True
        ):
            table.loc[index, "holm_adjusted"] = adjusted
            table.loc[index, "rejected"] = rejected
    return table


def _seconds(started: str, ended: str | None) -> float:
    if ended is None:
        return math.nan
    return (datetime.fromisoformat(ended) - datetime.fromisoformat(started)).total_seconds()


def compute_table(results: Results) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    training = 0.0
    for run in sorted(
        results.runs, key=lambda item: (item.condition, item.controller, item.training_seed)
    ):
        wall = _seconds(run.started_utc, run.ended_utc)
        same = [
            other
            for other in results.runs
            if (other.condition, other.controller) == (run.condition, run.controller)
        ]
        training += 0.0 if math.isnan(wall) else wall
        rows.append(
            {
                "kind": "training",
                "condition": run.condition,
                "controller": run.controller,
                "training_seed": run.training_seed,
                "n_training_seeds": len(same),
                "n_episodes": None if run.curve is None else int(run.curve["episodes"].iloc[-1]),
                "status": run.status,
                "steps": run.steps_completed,
                "wall_seconds": wall,
                "wall_includes_resumes": run.resumes > 0,
                "cpu_hours": wall / 3600.0,
            }
        )
    evaluation = 0.0
    episodes_total = 0
    for key in sorted(
        results.meta,
        key=lambda item: (item[0], item[1], -1 if item[2] is None else item[2], item[3]),
    ):
        condition, controller, seed, split = key
        frame = results.frames[key]
        wall = float(results.meta[key]["wall_seconds"])
        evaluation += wall
        episodes_total += len(frame)
        rows.append(
            {
                "kind": "evaluation",
                "condition": condition,
                "controller": controller,
                "training_seed": seed,
                "split": split,
                "n_training_seeds": results.n_seeds(condition, controller, split),
                "n_episodes": len(frame),
                "status": "completed",
                "steps": int(frame["steps"].sum()),
                "wall_seconds": wall,
                "cpu_hours": wall / 3600.0,
            }
        )
    for condition, controller, split in groups(results):
        pooled = pd.concat(results.policies(condition, controller, split))
        rows.append(
            {
                "kind": "step_cost",
                "condition": condition,
                "controller": controller,
                "split": split,
                "n_training_seeds": results.n_seeds(condition, controller, split),
                "n_episodes": results.n_episodes(condition, controller, split),
                "step_time_mean_ms": 1e3 * float(pooled["step_time_mean"].mean()),
                "step_time_p95_ms": 1e3 * float(pooled["step_time_p95"].mean()),
                "solve_time_mean_ms": 1e3 * float(pooled["solve_time_mean"].mean(skipna=True)),
                "solve_time_p95_ms": 1e3 * float(pooled["solve_time_p95"].mean(skipna=True)),
                "fallback_count_mean": float(pooled["fallback_count"].mean(skipna=True)),
            }
        )
    total = training + evaluation
    rows.append(
        {
            "kind": "total",
            "n_training_seeds": len(
                {(run.condition, run.controller, run.training_seed) for run in results.runs}
            ),
            "n_episodes": episodes_total,
            "steps": sum(run.steps_completed for run in results.runs),
            "wall_seconds": total,
            "cpu_hours": total / 3600.0,
        }
    )
    return _table(rows, COMPUTE_COLUMNS)


def environment_record(root: Path) -> dict[str, Any]:
    path = root / EXPERIMENT_MANIFEST
    if path.is_file():
        provenance = _read_json(path)["provenance"]
        return {
            "source": EXPERIMENT_MANIFEST,
            "git_commit": provenance["git_commit"],
            "git_dirty": provenance["git_dirty"],
            "hardware": provenance["cpu"],
            "packages": provenance["packages"],
            "cpu_hours_basis": "wall-clock seconds of single-threaded jobs, summed over jobs",
        }
    return {
        "source": "analysis host (the experiment manifest is missing)",
        "git_commit": None,
        "git_dirty": None,
        "hardware": cpu_info(),
        "packages": package_versions(),
        "cpu_hours_basis": "wall-clock seconds of single-threaded jobs, summed over jobs",
    }


def pilot_selection_table(results: Results, plan: Plan) -> pd.DataFrame:
    """Spec 6.1 C4.6: the smallest rho_beta within one Wilson half-width of the best."""
    candidates = []
    for condition in plan.conditions:
        if condition.factor not in (None, "rho_beta") or "hybrid" not in condition.controllers:
            continue
        for split in results.config.evaluation.splits:
            if not results.has(condition.name, "hybrid", split):
                continue
            frames = results.policies(condition.name, "hybrid", split)
            pooled = pd.concat(frames)
            interval = wilson_interval(int(pooled["success"].sum()), len(pooled))
            level = plan.base["rho_beta"] if condition.factor is None else condition.level
            candidates.append(
                {
                    "rho_beta": float(level),
                    "condition": condition.name,
                    "n_training_seeds": len(frames),
                    "n_episodes": len(frames[0]),
                    "success_rate": float(np.mean([frame["success"].mean() for frame in frames])),
                    "wilson_low": interval.low,
                    "wilson_high": interval.high,
                }
            )
    table = _table(candidates, SELECTION_COLUMNS)
    if table.empty:
        return table
    best = table.loc[table["success_rate"].idxmax()]
    half_width = (best["wilson_high"] - best["wilson_low"]) / 2.0
    table["within_tie_band"] = table["success_rate"] >= best["success_rate"] - half_width
    smallest = table.loc[table["within_tie_band"], "rho_beta"].min()
    table["selected"] = table["rho_beta"] == smallest
    return table.sort_values("rho_beta").reset_index(drop=True)


def effects_table(results: Results, plan: Plan, settings: AnalysisSettings) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in plan.conditions[1:]:
        for controller in condition.controllers:
            for split in results.splits(condition.name, controller):
                if not results.has(NOMINAL_CONDITION, controller, split):
                    continue
                for metric in PRIMARY_METRICS:
                    rows.append(
                        _effect_row(results, condition, controller, split, metric, settings)
                    )
    return _table(rows, EFFECT_COLUMNS)


def _effect_row(
    results: Results,
    condition: Any,
    controller: str,
    split: str,
    metric: str,
    settings: AnalysisSettings,
) -> dict[str, Any]:
    ours = results.matrix(condition.name, controller, split, metric)
    nominal = results.matrix(NOMINAL_CONDITION, controller, split, metric)
    row = _blank(EFFECT_COLUMNS)
    row.update(
        condition=condition.name,
        factor=condition.factor,
        level=str(condition.level),
        controller=controller,
        split=split,
        metric=metric,
        n_training_seeds=ours.shape[0] if controller in LEARNED_CONTROLLERS else 0,
        n_training_seeds_nominal=nominal.shape[0] if controller in LEARNED_CONTROLLERS else 0,
        n_episodes=ours.shape[1],
    )
    label = f"effect|{condition.name}|{controller}|{split}|{metric}"
    if controller not in LEARNED_CONTROLLERS:
        test = mean_difference_test(
            ours[0],
            nominal[0],
            settings.rng(label),
            n_bootstrap=settings.n_bootstrap,
            n_permutations=settings.n_permutations,
        )
        row.update(
            procedure="sign_flip_permutation_of_mean",
            estimate=test.mean_difference,
            ci_low=test.ci_low,
            ci_high=test.ci_high,
            p_value=test.p_value,
            note="exploratory; episode-level paired comparison against the nominal condition",
        )
        return row
    first, second = np.mean(ours, axis=1), np.mean(nominal, axis=1)
    if min(first.size, second.size) < 2:
        row.update(
            procedure="difference_of_seed_means",
            estimate=float(np.mean(first) - np.mean(second)),
            note="exploratory; descriptive because fewer than 2 training seeds",
        )
        return row
    test = independent_seed_groups(
        first, second, settings.rng(label), n_bootstrap=settings.n_bootstrap
    )
    row.update(
        procedure="mann_whitney_u_across_seeds",
        estimate=test.difference,
        ci_low=test.ci_low,
        ci_high=test.ci_high,
        p_value=test.mann_whitney_p_value,
        note="exploratory; independent seed groups, no multiplicity correction",
    )
    return row


def sweep_table(results: Results, plan: Plan) -> pd.DataFrame:
    by_name = {condition.name: condition for condition in plan.conditions}
    nominal: dict[tuple[str, str], float] = {}
    rows: list[dict[str, Any]] = []
    for condition, controller, split in groups(results):
        policies = results.policies(condition, controller, split)
        rates = np.array([frame["success"].mean() for frame in policies])
        pooled = pd.concat(policies)
        if condition == NOMINAL_CONDITION:
            nominal[(controller, split)] = float(np.mean(rates))
        spec = by_name[condition]
        rows.append(
            {
                "condition": condition,
                "factor": spec.factor,
                "level": None if spec.factor is None else str(spec.level),
                "controller": controller,
                "split": split,
                "n_training_seeds": len(policies) if controller in LEARNED_CONTROLLERS else 0,
                "n_episodes": len(policies[0]),
                "success_rate": float(np.mean(rates)),
                "success_seed_sd": float(np.std(rates, ddof=1)) if rates.size > 1 else math.nan,
                "terminal_miss_mean": float(pooled["terminal_miss"].mean()),
                "terminal_speed_mean": float(pooled["terminal_speed"].mean()),
            }
        )
    table = _table(rows, SWEEP_COLUMNS)
    reference = [nominal.get((row.controller, row.split), math.nan) for row in table.itertuples()]
    table["success_change_vs_nominal"] = table["success_rate"] - np.array(
        reference, dtype=np.float64
    )
    return table


def threshold_table(
    source_frames: Mapping[Key, pd.DataFrame], config: ExperimentConfig, config_dir: Path
) -> pd.DataFrame:
    plan = config.sensitivity
    frames = [frame for key, frame in source_frames.items() if key[0] == NOMINAL_CONDITION]
    if plan is None or not frames:
        return _table([], THRESHOLD_COLUMNS)
    base = frozen_thresholds(load_env_config(config_dir / "env" / "default.yaml").landing)
    grid = [
        ThresholdSet(speed, pad, base.tilt, base.rate)
        for speed in plan.v_soft
        for pad in plan.d_pad
    ]
    rescored = rescore_success(pd.concat(frames, ignore_index=True), grid)
    rows = []
    keys = ["controller", "split", "v_soft", "d_pad", "tilt", "rate"]
    for values, part in rescored.groupby(keys, sort=False):
        learned = part["training_seed"].notna().any()
        rates = part["success_rate"].to_numpy(dtype=np.float64)
        rows.append(
            {
                **dict(zip(keys, values, strict=True)),
                "n_training_seeds": len(part) if learned else 0,
                "n_episodes": int(part["n"].iloc[0]),
                "success_rate": float(np.mean(rates)),
                "seed_sd": float(np.std(rates, ddof=1)) if len(part) > 1 else math.nan,
            }
        )
    table = _table(rows, THRESHOLD_COLUMNS)
    table["rank"] = (
        table.groupby(["split", "v_soft", "d_pad"])["success_rate"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    return table


def write_table(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def analysis_tables(plan: Plan, settings: AnalysisSettings) -> dict[str, pd.DataFrame]:
    config = plan.config
    results = load_results(config, plan.root, plan)
    if not results.frames:
        raise ConfigError(f"no completed evaluation found in {plan.root}; run the evaluate stage")
    efficiency, curves = learning_tables(results, settings)
    tables = {
        "success_rates": success_table(results),
        "failure_categories": failure_table(results),
        "descriptive": descriptive_table(results, settings),
        "comparisons": comparison_table(results, settings),
        "per_seed_tests": per_seed_table(results),
        "learning_efficiency": efficiency,
        "learning_curves": curves,
        "compute": compute_table(results),
    }
    if config.kind == KIND_MAIN:
        tables["hypothesis_tests"] = hypothesis_table(results, efficiency, settings)
    if config.kind == KIND_PILOT and "rho_beta" in config.ablations:
        tables["pilot_selection"] = pilot_selection_table(results, plan)
    if config.kind in (KIND_PILOT, KIND_ABLATIONS):
        tables["ablation_effects"] = effects_table(results, plan, settings)
    if config.kind == KIND_SENSITIVITY and plan.source_root is not None:
        tables["sensitivity_sweeps"] = sweep_table(results, plan)
        source_frames, _ = load_frames(plan.source_root)
        tables["sensitivity_thresholds"] = threshold_table(source_frames, config, plan.config_dir)
    return tables


def analyze_experiment(
    plan: Plan, summary_dir: str | os.PathLike[str], settings: AnalysisSettings | None = None
) -> dict[str, Path]:
    chosen = AnalysisSettings() if settings is None else settings
    target = Path(summary_dir)
    tables = analysis_tables(plan, chosen)
    written = {name: write_table(frame, target / f"{name}.csv") for name, frame in tables.items()}
    environment = environment_record(plan.root)
    written["environment"] = write_json(target / "environment.json", environment)
    manifest_path = plan.root / EXPERIMENT_MANIFEST
    manifest = _read_json(manifest_path) if manifest_path.is_file() else None
    text = render_report(plan.config, tables, environment, manifest, chosen)
    report = target / "report.md"
    report.write_text(text, encoding="utf-8", newline="\n")
    written["report"] = report
    return written
