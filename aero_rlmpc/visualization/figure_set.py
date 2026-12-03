from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd
from matplotlib.figure import Figure

from aero_rlmpc.visualization.plots import (
    ablation_effects_figure,
    compute_cost_figure,
    degradation_figure,
    learning_curve_figure,
    metric_distribution_figure,
    sensitivity_figure,
    success_rate_figure,
)

Tables = Mapping[str, pd.DataFrame]
PRIMARY_METRICS = ("terminal_miss", "terminal_speed")
TRACKING_METRICS = ("rms_position_error", "rms_velocity_error", "control_effort")
SECONDARY_METRICS = ("touchdown_miss", "touchdown_speed", "touchdown_abs_theta")


@dataclass(frozen=True)
class FigureSpec:
    name: str
    title: str
    table: str
    build: Callable[[Tables, str | None], Figure]


FIGURES = (
    FigureSpec(
        "success_rates",
        "Success rate with Wilson intervals",
        "success_rates",
        lambda tables, condition: success_rate_figure(tables["success_rates"], condition),
    ),
    FigureSpec(
        "distributions_primary",
        "Terminal miss distance and speed (primary, all episodes)",
        "descriptive",
        lambda tables, condition: metric_distribution_figure(
            tables["descriptive"], PRIMARY_METRICS, condition
        ),
    ),
    FigureSpec(
        "distributions_tracking",
        "Tracking errors and control effort",
        "descriptive",
        lambda tables, condition: metric_distribution_figure(
            tables["descriptive"], TRACKING_METRICS, condition
        ),
    ),
    FigureSpec(
        "distributions_secondary",
        "Touchdown errors (secondary, conditional on touchdown)",
        "descriptive",
        lambda tables, condition: metric_distribution_figure(
            tables["descriptive"], SECONDARY_METRICS, condition
        ),
    ),
    FigureSpec(
        "degradation",
        "In-distribution to held-out degradation",
        "descriptive",
        lambda tables, condition: degradation_figure(tables["descriptive"], condition),
    ),
    FigureSpec(
        "learning_curves",
        "Learning curves (mean and bootstrap interval across seeds)",
        "learning_curves",
        lambda tables, condition: learning_curve_figure(tables["learning_curves"], condition),
    ),
    FigureSpec(
        "compute_cost",
        "Compute cost per control step",
        "compute",
        lambda tables, condition: compute_cost_figure(tables["compute"], condition),
    ),
    FigureSpec(
        "sensitivity",
        "Sensitivity sweeps",
        "sensitivity_sweeps",
        lambda tables, condition: sensitivity_figure(tables["sensitivity_sweeps"]),
    ),
    FigureSpec(
        "ablation_effects",
        "Ablation effects",
        "ablation_effects",
        lambda tables, condition: ablation_effects_figure(tables["ablation_effects"]),
    ),
)
FIGURE_SPECS = {spec.name: spec for spec in FIGURES}


def build_figures(
    tables: Tables, condition: str | None = None, names: Sequence[str] | None = None
) -> tuple[dict[str, Figure], dict[str, str]]:
    chosen = [spec.name for spec in FIGURES] if names is None else list(names)
    unknown = sorted(set(chosen) - set(FIGURE_SPECS))
    if unknown:
        raise ValueError(f"unknown figures {unknown}; expected a subset of {list(FIGURE_SPECS)}")
    figures: dict[str, Figure] = {}
    skipped: dict[str, str] = {}
    for name in chosen:
        spec = FIGURE_SPECS[name]
        frame = tables.get(spec.table)
        if frame is None or frame.empty:
            skipped[name] = f"the {spec.table} table is absent or has no rows"
            continue
        try:
            figures[name] = spec.build(tables, condition)
        except ValueError as exc:
            skipped[name] = str(exc)
    return figures, skipped
