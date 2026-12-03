from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from analysis_data import synthetic_frame
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from aero_rlmpc.experiments.analysis import TIERS
from aero_rlmpc.visualization import (
    METRIC_LABELS,
    DistributionGroup,
    ablation_effects_figure,
    compute_cost_figure,
    degradation_figure,
    distribution_groups,
    episode_distribution_figure,
    learning_curve_figure,
    metric_distribution_figure,
    metric_label,
    sensitivity_figure,
    success_rate_figure,
)

Tables = dict[str, pd.DataFrame]


def texts(figure: Figure) -> str:
    return " ".join(" ".join(item.get_text().split()) for item in figure.texts)


def legend_labels(ax: Axes) -> list[str]:
    return [item.get_text() for item in ax.get_legend().get_texts()]


def assert_counts_stated_separately(figure: Figure) -> None:
    text = texts(figure)
    assert "n independent training seeds (L1)" in text
    assert "(L2)" in text
    assert "evaluation episodes" in text or "validation episodes" in text


def test_metric_labels_cover_every_analysed_metric() -> None:
    assert set(METRIC_LABELS) == set(TIERS)
    assert metric_label("terminal_miss") == "Terminal miss distance |x|"
    with pytest.raises(ValueError, match="unknown metric 'nope'"):
        metric_label("nope")


def test_success_rate_figure_has_wilson_bars_for_every_controller_and_split(
    summary_tables: Tables,
) -> None:
    figure = success_rate_figure(summary_tables["success_rates"])
    (ax,) = figure.axes
    assert isinstance(figure, Figure)
    assert figure.get_suptitle() == "Soft-landing success rate by controller and split"
    assert ax.get_ylabel() == "Success rate (all episodes)"
    assert ax.get_xlabel() == "Evaluation split"
    assert [item.get_text() for item in ax.get_xticklabels()] == [
        "id_test",
        "ood_wind",
        "ood_atmos",
        "ood_combined",
    ]
    assert len(ax.patches) == 16
    assert legend_labels(ax) == [
        "C1 baseline",
        "C2 MPC-inspired",
        "C3 PPO (3 seeds)",
        "C4 hybrid (3 seeds)",
    ]
    assert "Wilson" in texts(figure)
    assert "id_test 6" in texts(figure)
    assert_counts_stated_separately(figure)


def test_success_rate_figure_skips_missing_groups_and_selects_conditions(
    summary_tables: Tables,
) -> None:
    table = summary_tables["success_rates"]
    thinned = table[~((table["controller"] == "ppo") & (table["split"] == "ood_wind"))]
    assert len(success_rate_figure(thinned, "nominal").axes[0].patches) == 15
    with pytest.raises(ValueError, match="unknown condition 'other' in success rate"):
        success_rate_figure(table, "other")
    with pytest.raises(ValueError, match="the success rate table has no rows"):
        success_rate_figure(table.iloc[0:0])
    renamed = table.assign(condition="rho_beta=0.1")
    assert "Condition: rho_beta=0.1" in texts(success_rate_figure(renamed))


def test_primary_distribution_figure_labels_primary_all_episode_metrics(
    summary_tables: Tables,
) -> None:
    figure = metric_distribution_figure(
        summary_tables["descriptive"], ["terminal_miss", "terminal_speed"]
    )
    first, second = figure.axes[:2]
    assert figure.get_suptitle() == "Primary metrics (all episodes)"
    assert first.get_ylabel() == "Terminal miss distance |x|"
    assert second.get_ylabel() == "Terminal speed |v|"
    assert "primary, all episodes" in first.get_title()
    assert "selection bias" not in texts(figure)
    assert not [item for item in first.texts if "excl." in item.get_text()]
    assert legend_labels(first)[2] == "C3 PPO (3 seeds)"
    assert_counts_stated_separately(figure)


def test_secondary_distribution_figure_is_labeled_secondary_with_excluded_counts(
    summary_tables: Tables,
) -> None:
    table = summary_tables["descriptive"]
    figure = metric_distribution_figure(table, ["touchdown_miss", "touchdown_speed"], "nominal")
    first = figure.axes[0]
    assert figure.get_suptitle().startswith("Secondary metrics (conditional on touchdown")
    assert "secondary, conditional on touchdown" in first.get_title()
    assert "selection bias" in texts(figure)
    excluded = {item.get_text() for item in first.texts if "excl." in item.get_text()}
    expected = table[(table["metric"] == "touchdown_miss") & (table["n_excluded"] > 0)]
    assert excluded
    assert excluded <= {f"{int(value)} excl." for value in expected["n_excluded"]}


def test_mixed_tiers_use_the_generic_title(summary_tables: Tables) -> None:
    figure = metric_distribution_figure(
        summary_tables["descriptive"], ["terminal_miss", "touchdown_miss"]
    )
    assert figure.get_suptitle() == "Metric distributions"
    assert "selection bias" in texts(figure)


def test_distribution_figure_handles_missing_spread_and_all_excluded_groups(
    summary_tables: Tables,
) -> None:
    table = summary_tables["descriptive"].copy()
    target = (table["metric"] == "touchdown_miss") & (table["split"] == "id_test")
    first = table.index[target & (table["controller"] == "baseline")][0]
    second = table.index[target & (table["controller"] == "mpc")][0]
    table.loc[first, "sd"] = math.nan
    table.loc[second, ["n_valid", "mean", "sd", "median"]] = [0, math.nan, math.nan, math.nan]
    table.loc[second, "n_excluded"] = 6
    figure = metric_distribution_figure(table, ["touchdown_miss"])
    assert any(item.get_text() == "6 excl." for item in figure.axes[0].texts)


def test_distribution_figure_rejects_bad_requests(summary_tables: Tables) -> None:
    table = summary_tables["descriptive"]
    with pytest.raises(ValueError, match="metrics must not be empty"):
        metric_distribution_figure(table, [])
    with pytest.raises(ValueError, match="unknown metric 'nope'"):
        metric_distribution_figure(table, ["nope"])
    without = table[table["metric"] != "terminal_miss"]
    with pytest.raises(ValueError, match="no rows for metric 'terminal_miss'"):
        metric_distribution_figure(without, ["terminal_miss"])


def episode_frames() -> dict[tuple[str, str, int | None, str], pd.DataFrame]:
    return {
        ("nominal", "mpc", None, "id_test"): synthetic_frame("mpc", None, "id_test", 12),
        ("nominal", "baseline", None, "id_test"): synthetic_frame("baseline", None, "id_test", 12),
        ("nominal", "ppo", 0, "id_test"): synthetic_frame("ppo", 0, "id_test", 12),
        ("nominal", "ppo", 1, "id_test"): synthetic_frame("ppo", 1, "id_test", 12),
        ("nominal", "ppo", 0, "ood_wind"): synthetic_frame("ppo", 0, "ood_wind", 12),
    }


def test_distribution_groups_pool_training_seeds_and_count_exclusions() -> None:
    groups = distribution_groups(episode_frames(), "nominal", "id_test", "touchdown_miss")
    assert [group.controller for group in groups] == ["baseline", "mpc", "ppo"]
    baseline, _, ppo = groups
    assert (baseline.n_training_seeds, baseline.n_episodes) == (0, 12)
    assert (ppo.n_training_seeds, ppo.n_episodes) == (2, 12)
    assert ppo.values.size + ppo.n_excluded == 24
    assert baseline.values.size + baseline.n_excluded == 12
    assert not baseline.values.flags.writeable


def test_distribution_groups_reject_unknown_selection() -> None:
    with pytest.raises(ValueError, match="no episode records for condition 'x'"):
        distribution_groups(episode_frames(), "x", "id_test", "terminal_miss")
    with pytest.raises(ValueError, match="unknown metric"):
        distribution_groups(episode_frames(), "nominal", "id_test", "nope")


def test_distribution_group_validates_fields() -> None:
    with pytest.raises(ValueError, match="unknown controller"):
        DistributionGroup("lqr", np.zeros(2), 0, 0, 1)
    with pytest.raises(ValueError, match="finite"):
        DistributionGroup("mpc", np.array([1.0, math.nan]), 0, 0, 1)
    with pytest.raises(ValueError, match="one-dimensional"):
        DistributionGroup("mpc", np.zeros((2, 2)), 0, 0, 1)
    with pytest.raises(ValueError, match="n_excluded must be a non-negative integer"):
        DistributionGroup("mpc", np.zeros(2), -1, 0, 1)
    with pytest.raises(ValueError, match="n_training_seeds must be a non-negative integer"):
        DistributionGroup("mpc", np.zeros(2), 0, True, 1)


def test_episode_distribution_figure_reports_counts_and_selection_bias() -> None:
    groups = distribution_groups(episode_frames(), "nominal", "id_test", "touchdown_speed")
    figure = episode_distribution_figure(groups, "touchdown_speed", "id_test", "secondary")
    (ax,) = figure.axes
    assert figure.get_suptitle() == "Per-episode distribution"
    assert "secondary, conditional on touchdown" in ax.get_title()
    assert ax.get_ylabel() == "Touchdown speed |v|"
    labels = [item.get_text() for item in ax.get_xticklabels()]
    assert labels[0].startswith("C1 baseline\nn=")
    assert "excluded" in labels[0]
    assert labels[2].endswith("2 seeds")
    assert "selection bias" in texts(figure)
    assert_counts_stated_separately(figure)


def test_episode_distribution_figure_skips_boxes_without_values() -> None:
    groups = [
        DistributionGroup("baseline", np.array([0.1, 0.3, 0.2]), 0, 0, 3),
        DistributionGroup("mpc", np.empty(0), 3, 0, 3),
    ]
    figure = episode_distribution_figure(groups, "terminal_miss", "id_test", "primary")
    assert len(figure.axes[0].patches) == 1
    assert "selection bias" not in texts(figure)
    with pytest.raises(ValueError, match="groups must not be empty"):
        episode_distribution_figure([], "terminal_miss", "id_test", "primary")


def test_degradation_figure_compares_id_with_held_out_splits(summary_tables: Tables) -> None:
    table = summary_tables["descriptive"]
    thinned = table[~((table["controller"] == "hybrid") & (table["split"] == "ood_wind"))]
    figure = degradation_figure(thinned)
    left, right = figure.axes
    assert figure.get_suptitle() == "In-distribution to held-out degradation"
    assert left.get_ylabel() == "Success rate (all episodes)"
    assert right.get_ylabel() == "Change in success rate vs. id_test"
    assert [item.get_text() for item in right.get_xticklabels()] == [
        "ood_wind",
        "ood_atmos",
        "ood_combined",
    ]
    assert len(right.patches) == 12
    assert_counts_stated_separately(figure)


def test_degradation_figure_requires_id_and_held_out_splits(summary_tables: Tables) -> None:
    table = summary_tables["descriptive"]
    with pytest.raises(ValueError, match="needs the id_test split"):
        degradation_figure(table[table["split"] != "id_test"])
    with pytest.raises(ValueError, match="at least one held-out split"):
        degradation_figure(table[table["split"] == "id_test"])


def test_learning_curve_figure_shows_mean_and_interval_per_learned_controller(
    summary_tables: Tables,
) -> None:
    figure = learning_curve_figure(summary_tables["learning_curves"])
    (ax,) = figure.axes
    assert ax.get_xlabel() == "Training steps"
    assert ax.get_ylabel() == "Validation success rate"
    assert legend_labels(ax) == ["C3 PPO (3 seeds)", "C4 hybrid (3 seeds)"]
    assert len(ax.lines) == 2
    assert len(ax.collections) == 2
    assert "validation episodes per evaluation point" in texts(figure)
    assert_counts_stated_separately(figure)
    with pytest.raises(ValueError, match="no rows"):
        learning_curve_figure(summary_tables["learning_curves"].iloc[0:0])


def test_compute_cost_figure_has_step_and_solve_time_panels(summary_tables: Tables) -> None:
    figure = compute_cost_figure(summary_tables["compute"])
    step, solve = figure.axes
    assert figure.get_suptitle() == "Compute cost per control step"
    assert step.get_title() == "Controller step time"
    assert solve.get_title() == "MPC solve time"
    assert step.get_ylabel() == "Milliseconds per control step"
    assert len(step.patches) == 4
    assert "split: id_test" in texts(figure)
    assert_counts_stated_separately(figure)


def test_compute_cost_figure_selects_splits(summary_tables: Tables) -> None:
    table = summary_tables["compute"]
    assert "split: ood_wind" in texts(compute_cost_figure(table, split="ood_wind"))
    without_id = table[table["split"] != "id_test"]
    assert "split: ood_wind" in texts(compute_cost_figure(without_id))
    with pytest.raises(ValueError, match="unknown split 'nope'"):
        compute_cost_figure(table, split="nope")
    with pytest.raises(ValueError, match="the compute table has no rows"):
        compute_cost_figure(table[table["kind"] == "total"])


def test_sensitivity_figure_has_one_panel_per_factor_with_nominal_reference(
    summary_tables: Tables,
) -> None:
    figure = sensitivity_figure(summary_tables["sensitivity_sweeps"])
    axes = figure.axes[:3]
    assert [ax.get_xlabel() for ax in axes] == ["max_thrust", "drag_scale", "density_scale"]
    assert axes[0].get_ylabel() == "Success rate (all episodes)"
    assert len(axes[0].lines) >= 4
    assert len(axes[0].collections) == 4
    assert "exploratory" in texts(figure)
    assert_counts_stated_separately(figure)


def test_sensitivity_figure_tolerates_missing_nominal_and_controller_rows(
    summary_tables: Tables,
) -> None:
    table = summary_tables["sensitivity_sweeps"]
    thinned = table[
        (table["condition"] != "nominal")
        & ~((table["controller"] == "mpc") & (table["factor"] == "max_thrust"))
    ]
    figure = sensitivity_figure(thinned)
    assert len(figure.axes[0].collections) == 3
    with pytest.raises(ValueError, match="no sweep rows for split 'nope'"):
        sensitivity_figure(table, "nope")


def test_ablation_effects_figure_draws_one_interval_per_effect(summary_tables: Tables) -> None:
    table = summary_tables["ablation_effects"]
    figure = ablation_effects_figure(table)
    (ax,) = figure.axes
    labels = [item.get_text() for item in ax.get_yticklabels()]
    assert labels == [
        "rho_beta=0.1 | hybrid | id_test (3 vs 3 seeds)",
        "horizon=5 | mpc | id_test (0 vs 0 seeds)",
    ]
    assert ax.get_xlabel() == "Success rate: effect relative to the nominal condition"
    assert figure.get_suptitle() == "Ablation effects"
    assert "descriptive" in texts(figure)
    assert_counts_stated_separately(figure)
    assert ablation_effects_figure(table, split="id_test").axes[0].get_ylim() == ax.get_ylim()


def test_ablation_effects_figure_rejects_empty_selections(summary_tables: Tables) -> None:
    table = summary_tables["ablation_effects"]
    with pytest.raises(ValueError, match="no rows for metric 'terminal_miss'"):
        ablation_effects_figure(table, "terminal_miss")
    with pytest.raises(ValueError, match="no rows for metric 'success'"):
        ablation_effects_figure(table, split="ood_wind")
    with pytest.raises(ValueError, match="unknown metric"):
        ablation_effects_figure(table, "nope")


def test_distribution_figure_skips_groups_missing_from_the_table(summary_tables: Tables) -> None:
    table = summary_tables["descriptive"]
    thinned = table[~((table["controller"] == "mpc") & (table["split"] == "ood_wind"))]
    figure = metric_distribution_figure(thinned, ["terminal_miss"])
    assert len(figure.axes[0].lines) < len(
        metric_distribution_figure(table, ["terminal_miss"]).axes[0].lines
    )
