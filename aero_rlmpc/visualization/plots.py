from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray

from aero_rlmpc.evaluation.statistics import wilson_interval
from aero_rlmpc.experiments.analysis import Key
from aero_rlmpc.experiments.config import NOMINAL_CONDITION, SENSITIVITY_SPLIT, SWEEP_FACTORS
from aero_rlmpc.visualization.style import (
    controller_style,
    count_caption,
    finish_figure,
    new_figure,
    offsets,
    ordered_controllers,
    ordered_splits,
    slot_width,
)

ID_SPLIT = "id_test"
HELD_OUT_SPLITS = ("ood_wind", "ood_atmos", "ood_combined")
METRIC_LABELS = MappingProxyType(
    {
        "success": "Success rate",
        "terminal_miss": "Terminal miss distance |x|",
        "terminal_speed": "Terminal speed |v|",
        "rms_position_error": "RMS position error",
        "rms_velocity_error": "RMS velocity error",
        "control_effort": "Normalized control effort",
        "control_smoothness": "Control smoothness",
        "soft_violation_fraction": "Soft tilt-violation fraction",
        "residual_mean_throttle": "Mean throttle residual",
        "residual_mean_torque": "Mean torque residual",
        "residual_bound_fraction": "Residual at-bound fraction",
        "residual_clip_fraction": "Residual clip fraction",
        "fallback_count": "MPC fallback count",
        "touchdown_miss": "Pad miss distance |x| at touchdown",
        "touchdown_speed": "Touchdown speed |v|",
        "touchdown_vx": "Touchdown v_x",
        "touchdown_vz": "Touchdown v_z",
        "touchdown_abs_theta": "Touchdown |theta|",
        "touchdown_abs_omega": "Touchdown |omega|",
    }
)
TIER_NOTES = MappingProxyType(
    {
        "primary": "primary, all episodes",
        "diagnostic": "diagnostic",
        "secondary": "secondary, conditional on touchdown",
    }
)
TIER_TITLES = MappingProxyType(
    {
        "primary": "Primary metrics (all episodes)",
        "diagnostic": "Diagnostic metrics",
        "secondary": "Secondary metrics (conditional on touchdown; excluded counts shown)",
    }
)
SELECTION_BIAS_NOTE = (
    "Secondary metrics exist only for episodes that touch down, so comparing them across "
    "controllers can be affected by selection bias; episodes without touchdown are excluded."
)


def metric_label(metric: str) -> str:
    if metric not in METRIC_LABELS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {sorted(METRIC_LABELS)}")
    return METRIC_LABELS[metric]


def _rows(table: pd.DataFrame, condition: str | None, what: str) -> tuple[str, pd.DataFrame]:
    available = list(dict.fromkeys(table["condition"].dropna()))
    if not available:
        raise ValueError(f"the {what} table has no rows")
    if condition is None:
        condition = NOMINAL_CONDITION if NOMINAL_CONDITION in available else available[0]
    if condition not in available:
        raise ValueError(f"unknown condition {condition!r} in {what}; expected one of {available}")
    return condition, table[table["condition"] == condition]


def _legend(
    ax: Axes, controllers: Sequence[str], seeds: Mapping[str, int], patches: bool, loc: str = "best"
) -> None:
    handles: list[Patch | Line2D] = []
    for name in controllers:
        style = controller_style(name)
        label = style.label if seeds[name] == 0 else f"{style.label} ({seeds[name]} seeds)"
        if patches:
            handles.append(
                Patch(facecolor=style.color, edgecolor="black", hatch=style.hatch, label=label)
            )
        else:
            handles.append(
                Line2D([], [], color=style.color, marker=style.marker, linestyle="-", label=label)
            )
    ax.legend(handles=handles, fontsize=8, loc=loc, ncols=len(handles) if loc != "best" else 1)


def _seed_counts(rows: pd.DataFrame, controllers: Sequence[str]) -> dict[str, int]:
    counts = rows.groupby("controller")["n_training_seeds"].max().fillna(0)
    return {name: int(counts[name]) for name in controllers}


def success_rate_figure(success_rates: pd.DataFrame, condition: str | None = None) -> Figure:
    name, rows = _rows(success_rates, condition, "success rate")
    controllers = ordered_controllers(rows["controller"])
    splits = ordered_splits(rows["split"])
    slot = slot_width(len(controllers))
    shifts = offsets(len(controllers))
    figure = new_figure(9.0, 4.8)
    ax = figure.subplots()
    for index, controller in enumerate(controllers):
        style = controller_style(controller)
        for position, split in enumerate(splits):
            group = rows[(rows["controller"] == controller) & (rows["split"] == split)]
            if group.empty:
                continue
            group = group.sort_values("training_seed")
            centre = position + shifts[index]
            ax.bar(
                centre,
                float(group["rate"].mean()),
                slot * 0.95,
                color=style.color,
                alpha=0.6,
                hatch=style.hatch,
                edgecolor="black",
                linewidth=0.5,
            )
            count = len(group)
            spread = (np.arange(count) - (count - 1) / 2) * (0.6 * slot / count)
            rate = group["rate"].to_numpy(dtype=np.float64)
            low = np.maximum(rate - group["wilson_low"].to_numpy(dtype=np.float64), 0.0)
            high = np.maximum(group["wilson_high"].to_numpy(dtype=np.float64) - rate, 0.0)
            ax.errorbar(
                centre + spread,
                rate,
                yerr=[low, high],
                fmt=style.marker,
                color="black",
                markerfacecolor=style.color,
                markersize=4,
                capsize=2,
                linewidth=1,
            )
    ax.set_xticks(range(len(splits)), splits)
    ax.set_ylim(0.0, 1.25)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_ylabel("Success rate (all episodes)")
    ax.set_xlabel("Evaluation split")
    ax.grid(axis="y", alpha=0.3)
    _legend(ax, controllers, _seed_counts(rows, controllers), patches=True, loc="upper center")
    caption = (
        f"Bars: success rate; whiskers: 95% Wilson interval per policy (episode-level for C1/C2, "
        f"one marker per independent training seed for learned controllers). Condition: {name}. "
        f"{count_caption(rows)}"
    )
    return finish_figure(figure, "Soft-landing success rate by controller and split", caption)


def _tier_title(tiers: set[str]) -> str:
    return TIER_TITLES[next(iter(tiers))] if len(tiers) == 1 else "Metric distributions"


def metric_distribution_figure(
    descriptive: pd.DataFrame, metrics: Sequence[str], condition: str | None = None
) -> Figure:
    if not metrics:
        raise ValueError("metrics must not be empty")
    name, rows = _rows(descriptive, condition, "descriptive")
    controllers = ordered_controllers(rows["controller"])
    splits = ordered_splits(rows["split"])
    shifts = offsets(len(controllers))
    figure = new_figure(4.6 * len(metrics) + 1.0, 4.8)
    axes = figure.subplots(1, len(metrics), squeeze=False)[0]
    tiers: set[str] = set()
    for ax, metric in zip(axes, metrics, strict=True):
        panel = rows[rows["metric"] == metric]
        label = metric_label(metric)
        if panel.empty:
            raise ValueError(f"the descriptive table has no rows for metric {metric!r}")
        tier = str(panel["tier"].iloc[0])
        tiers.add(tier)
        for index, controller in enumerate(controllers):
            style = controller_style(controller)
            for position, split in enumerate(splits):
                group = panel[(panel["controller"] == controller) & (panel["split"] == split)]
                if group.empty:
                    continue
                row = group.iloc[0]
                centre = position + shifts[index]
                valid = int(row["n_valid"]) > 0
                top = 0.0
                if valid:
                    spread = 0.0 if math.isnan(row["sd"]) else float(row["sd"])
                    top = float(row["mean"]) + spread
                    ax.errorbar(
                        centre,
                        float(row["mean"]),
                        yerr=spread,
                        fmt=style.marker,
                        color=style.color,
                        markersize=5,
                        capsize=3,
                    )
                    ax.plot(centre, float(row["median"]), marker="_", markersize=11, color="black")
                if int(row["n_excluded"]) > 0:
                    ax.annotate(
                        f"{int(row['n_excluded'])} excl.",
                        (centre, top),
                        xytext=(0, 3),
                        textcoords="offset points",
                        rotation=90,
                        ha="center",
                        va="bottom",
                        fontsize=6,
                    )
        ax.set_xticks(range(len(splits)), splits, rotation=20)
        ax.set_ylabel(label)
        ax.set_title(f"{label}\n({TIER_NOTES[tier]})", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    _legend(axes[0], controllers, _seed_counts(rows, controllers), patches=False)
    notes = [
        "Markers: mean with +/- 1 SD over all pooled episodes; black dash: median "
        "(descriptive; learned controllers pool the episodes of all their training seeds)."
    ]
    if "secondary" in tiers:
        notes.append(SELECTION_BIAS_NOTE)
    caption = f"Condition: {name}. {' '.join(notes)} {count_caption(rows)}"
    return finish_figure(figure, _tier_title(tiers), caption)


@dataclass(frozen=True)
class DistributionGroup:
    controller: str
    values: NDArray[np.float64]
    n_excluded: int
    n_training_seeds: int
    n_episodes: int

    def __post_init__(self) -> None:
        controller_style(self.controller)
        values = np.array(self.values, dtype=np.float64)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("values must be a one-dimensional finite array")
        values.flags.writeable = False
        object.__setattr__(self, "values", values)
        for name in ("n_excluded", "n_training_seeds", "n_episodes"):
            count = getattr(self, name)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {count!r}")


def distribution_groups(
    frames: Mapping[Key, pd.DataFrame], condition: str, split: str, metric: str
) -> list[DistributionGroup]:
    metric_label(metric)
    pooled: dict[str, list[pd.DataFrame]] = {}
    for (frame_condition, controller, _, frame_split), frame in frames.items():
        if frame_condition == condition and frame_split == split:
            pooled.setdefault(controller, []).append(frame)
    if not pooled:
        raise ValueError(f"no episode records for condition {condition!r} and split {split!r}")
    groups = []
    for controller in ordered_controllers(pooled):
        values = np.concatenate(
            [frame[metric].to_numpy(dtype=np.float64) for frame in pooled[controller]]
        )
        finite = values[~np.isnan(values)]
        learned = any(frame["training_seed"].notna().any() for frame in pooled[controller])
        groups.append(
            DistributionGroup(
                controller,
                finite,
                int(values.size - finite.size),
                len(pooled[controller]) if learned else 0,
                len(pooled[controller][0]),
            )
        )
    return groups


def episode_distribution_figure(
    groups: Sequence[DistributionGroup], metric: str, split: str, tier: str
) -> Figure:
    if not groups:
        raise ValueError("groups must not be empty")
    label = metric_label(metric)
    figure = new_figure(7.0, 4.8)
    ax = figure.subplots()
    ticks = []
    for position, group in enumerate(groups):
        style = controller_style(group.controller)
        if group.values.size:
            parts = ax.boxplot(
                group.values,
                positions=[position],
                widths=0.6,
                patch_artist=True,
                showmeans=True,
                meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"},
                medianprops={"color": "black"},
            )
            parts["boxes"][0].set(facecolor=style.color, alpha=0.6, hatch=style.hatch)
        seeds = "" if group.n_training_seeds == 0 else f", {group.n_training_seeds} seeds"
        ticks.append(f"{style.label}\nn={group.values.size}, excluded {group.n_excluded}{seeds}")
    ax.set_xticks(range(len(groups)), ticks, fontsize=8)
    ax.set_ylabel(label)
    ax.set_title(f"{label} ({TIER_NOTES[tier]}), split {split}", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    counts = pd.DataFrame(
        {
            "controller": [group.controller for group in groups],
            "n_training_seeds": [group.n_training_seeds for group in groups],
            "n_episodes": [group.n_episodes for group in groups],
            "split": split,
        }
    )
    notes = "Boxes: quartiles and 1.5 IQR whiskers over all pooled episodes; diamond: mean."
    if tier == "secondary":
        notes = f"{notes} {SELECTION_BIAS_NOTE}"
    return finish_figure(figure, "Per-episode distribution", f"{notes} {count_caption(counts)}")


def _interval(row: pd.Series) -> tuple[float, float, float]:
    if row["n_training_seeds"] > 0:
        return float(row["seed_mean"]), float(row["seed_ci_low"]), float(row["seed_ci_high"])
    pooled = int(row["n_pooled_episodes"])
    interval = wilson_interval(round(float(row["mean"]) * pooled), pooled)
    return interval.estimate, interval.low, interval.high


def degradation_figure(descriptive: pd.DataFrame, condition: str | None = None) -> Figure:
    name, rows = _rows(descriptive, condition, "descriptive")
    success = rows[rows["metric"] == "success"]
    if ID_SPLIT not in set(success["split"]):
        raise ValueError(f"degradation needs the {ID_SPLIT} split")
    held_out = [split for split in HELD_OUT_SPLITS if split in set(success["split"])]
    if not held_out:
        raise ValueError(f"degradation needs at least one held-out split of {HELD_OUT_SPLITS}")
    splits = [ID_SPLIT, *held_out]
    controllers = ordered_controllers(success["controller"])
    values: dict[tuple[str, str], tuple[float, float, float]] = {
        (row["controller"], row["split"]): _interval(row)
        for _, row in success.iterrows()
        if row["split"] in splits
    }
    missing = (math.nan, math.nan, math.nan)
    figure = new_figure(10.0, 4.6)
    left, right = figure.subplots(1, 2)
    shifts = offsets(len(controllers), 0.3)
    bar_slot = slot_width(len(controllers))
    bar_shifts = offsets(len(controllers))
    for index, controller in enumerate(controllers):
        style = controller_style(controller)
        triples = np.array([values.get((controller, split), missing) for split in splits])
        positions = np.arange(len(splits)) + shifts[index]
        left.errorbar(
            positions,
            triples[:, 0],
            yerr=[
                np.maximum(triples[:, 0] - triples[:, 1], 0.0),
                np.maximum(triples[:, 2] - triples[:, 0], 0.0),
            ],
            color=style.color,
            marker=style.marker,
            capsize=3,
            linewidth=1.2,
        )
        change = triples[1:, 0] - triples[0, 0]
        right.bar(
            np.arange(len(held_out)) + bar_shifts[index],
            change,
            bar_slot * 0.95,
            color=style.color,
            alpha=0.6,
            hatch=style.hatch,
            edgecolor="black",
            linewidth=0.5,
        )
    left.set_xticks(range(len(splits)), splits, rotation=15)
    left.set_ylim(0.0, 1.05)
    left.set_ylabel("Success rate (all episodes)")
    left.set_title("Success rate by split", fontsize=9)
    right.set_xticks(range(len(held_out)), held_out, rotation=15)
    right.axhline(0.0, color="black", linewidth=0.8)
    right.set_ylabel(f"Change in success rate vs. {ID_SPLIT}")
    right.set_title("Degradation on held-out splits", fontsize=9)
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.3)
    _legend(left, controllers, _seed_counts(success, controllers), patches=False)
    caption = (
        f"Condition: {name}. Intervals: 95% Wilson (C1/C2, episode level) or 95% bootstrap across "
        "training seeds (learned controllers, L1). Right: differences of point estimates, "
        f"descriptive only. {count_caption(success)}"
    )
    return finish_figure(figure, "In-distribution to held-out degradation", caption)


def learning_curve_figure(curves: pd.DataFrame, condition: str | None = None) -> Figure:
    name, rows = _rows(curves, condition, "learning curve")
    controllers = ordered_controllers(rows["controller"])
    figure = new_figure(7.5, 4.6)
    ax = figure.subplots()
    for controller in controllers:
        style = controller_style(controller)
        curve = rows[rows["controller"] == controller].sort_values("timesteps")
        steps = curve["timesteps"].to_numpy(dtype=np.float64)
        ax.plot(steps, curve["mean"], color=style.color, marker=style.marker, markersize=4)
        ax.fill_between(
            steps,
            curve["ci_low"].to_numpy(dtype=np.float64),
            curve["ci_high"].to_numpy(dtype=np.float64),
            color=style.color,
            alpha=0.25,
            linewidth=0,
        )
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Validation success rate")
    ax.grid(alpha=0.3)
    _legend(ax, controllers, _seed_counts(rows, controllers), patches=False)
    caption = (
        f"Line: mean across independent training seeds; band: 95% percentile bootstrap interval "
        f"over training seeds (L1). Condition: {name}. "
        f"{count_caption(rows, by=None, episodes='validation episodes per evaluation point')}"
    )
    return finish_figure(figure, "Learning curves on the validation split", caption)


def compute_cost_figure(
    compute: pd.DataFrame, condition: str | None = None, split: str | None = None
) -> Figure:
    name, rows = _rows(compute[compute["kind"] == "step_cost"], condition, "compute")
    splits = ordered_splits(rows["split"])
    chosen = split or (ID_SPLIT if ID_SPLIT in splits else splits[0])
    if chosen not in splits:
        raise ValueError(f"unknown split {chosen!r} in compute; expected one of {splits}")
    rows = rows[rows["split"] == chosen]
    controllers = ordered_controllers(rows["controller"])
    figure = new_figure(9.0, 4.6)
    panels = figure.subplots(1, 2)
    for ax, (title, prefix) in zip(
        panels,
        (("Controller step time", "step_time"), ("MPC solve time", "solve_time")),
        strict=True,
    ):
        for position, controller in enumerate(controllers):
            style = controller_style(controller)
            row = rows[rows["controller"] == controller].iloc[0]
            ax.bar(
                position,
                row[f"{prefix}_mean_ms"],
                0.6,
                color=style.color,
                alpha=0.6,
                hatch=style.hatch,
                edgecolor="black",
                linewidth=0.5,
            )
            ax.plot(position, row[f"{prefix}_p95_ms"], marker="v", color="black", linestyle="")
        ax.set_xticks(range(len(controllers)), [controller_style(c).label for c in controllers])
        ax.tick_params(axis="x", labelrotation=20)
        ax.set_yscale("log")
        ax.set_ylabel("Milliseconds per control step")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    caption = (
        f"Bars: mean; triangles: 95th percentile, averaged over policies and episodes. Wall-clock "
        f"on the recorded hardware (CPU, single thread); controllers without an optimizer have no "
        f"solve time. Condition: {name}, split: {chosen}. {count_caption(rows)}"
    )
    return finish_figure(figure, "Compute cost per control step", caption)


def sensitivity_figure(sweeps: pd.DataFrame, split: str = SENSITIVITY_SPLIT) -> Figure:
    rows = sweeps[sweeps["split"] == split]
    factors = [factor for factor in SWEEP_FACTORS if factor in set(rows["factor"].dropna())]
    if not factors:
        raise ValueError(f"the sensitivity table has no sweep rows for split {split!r}")
    nominal = rows[rows["condition"] == NOMINAL_CONDITION]
    controllers = ordered_controllers(rows["controller"])
    figure = new_figure(4.6 * len(factors) + 1.0, 4.6)
    axes = figure.subplots(1, len(factors), squeeze=False)[0]
    for ax, factor in zip(axes, factors, strict=True):
        for controller in controllers:
            style = controller_style(controller)
            sweep = rows[(rows["factor"] == factor) & (rows["controller"] == controller)].copy()
            if sweep.empty:
                continue
            sweep["numeric"] = pd.to_numeric(sweep["level"])
            sweep = sweep.sort_values("numeric")
            ax.errorbar(
                sweep["numeric"],
                sweep["success_rate"],
                yerr=sweep["success_seed_sd"].fillna(0.0).to_numpy(dtype=np.float64),
                color=style.color,
                marker=style.marker,
                capsize=3,
                linewidth=1.2,
            )
            reference = nominal[nominal["controller"] == controller]
            if not reference.empty:
                ax.axhline(
                    float(reference["success_rate"].iloc[0]),
                    color=style.color,
                    linestyle=":",
                    linewidth=1,
                )
        ax.set_xlabel(factor)
        ax.set_ylabel("Success rate (all episodes)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
    _legend(axes[0], controllers, _seed_counts(rows, controllers), patches=False)
    caption = (
        "Evaluation-only sweeps of the frozen policies (exploratory). Markers: success rate, "
        "whiskers: SD across training seeds (learned controllers); dotted lines: nominal value "
        f"of each controller. Split: {split}. {count_caption(rows)}"
    )
    return finish_figure(figure, "Sensitivity to provisional parameters", caption)


def ablation_effects_figure(
    effects: pd.DataFrame, metric: str = "success", split: str | None = None
) -> Figure:
    metric_label(metric)
    rows = effects[effects["metric"] == metric]
    if split is not None:
        rows = rows[rows["split"] == split]
    if rows.empty:
        raise ValueError(f"the ablation effects table has no rows for metric {metric!r}")
    rows = rows.reset_index(drop=True)
    figure = new_figure(9.5, 0.45 * len(rows) + 2.6)
    ax = figure.subplots()
    estimate = rows["estimate"].to_numpy(dtype=np.float64)
    low = np.maximum(estimate - rows["ci_low"].fillna(rows["estimate"]).to_numpy(), 0.0)
    high = np.maximum(rows["ci_high"].fillna(rows["estimate"]).to_numpy() - estimate, 0.0)
    for position, row in rows.iterrows():
        style = controller_style(row["controller"])
        ax.errorbar(
            estimate[position],
            position,
            xerr=[[low[position]], [high[position]]],
            color=style.color,
            marker=style.marker,
            capsize=3,
            linewidth=1.2,
        )
    labels = [
        f"{row['condition']} | {row['controller']} | {row['split']} "
        f"({int(row['n_training_seeds'])} vs {int(row['n_training_seeds_nominal'])} seeds)"
        for _, row in rows.iterrows()
    ]
    ax.set_yticks(range(len(rows)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel(f"{metric_label(metric)}: effect relative to the nominal condition")
    ax.grid(axis="x", alpha=0.3)
    caption = (
        "Exploratory effects with 95% intervals where available (rows without an interval are "
        "descriptive); no multiplicity correction. Seeds listed as ablated vs. nominal. "
        f"{count_caption(rows)}"
    )
    return finish_figure(figure, "Ablation effects", caption)
