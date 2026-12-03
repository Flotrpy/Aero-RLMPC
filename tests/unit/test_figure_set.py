from __future__ import annotations

import pandas as pd
import pytest
from matplotlib.figure import Figure

from aero_rlmpc.visualization.figure_set import FIGURE_SPECS, FIGURES, build_figures

Tables = dict[str, pd.DataFrame]


def test_every_figure_is_built_from_a_full_summary(summary_tables: Tables) -> None:
    figures, skipped = build_figures(summary_tables)
    assert skipped == {}
    assert list(figures) == [spec.name for spec in FIGURES]
    assert all(isinstance(figure, Figure) for figure in figures.values())
    assert len(FIGURE_SPECS) == len(FIGURES)


def test_missing_and_empty_tables_are_skipped_with_a_reason(summary_tables: Tables) -> None:
    tables = {
        key: value
        for key, value in summary_tables.items()
        if key not in ("sensitivity_sweeps", "ablation_effects")
    }
    tables["learning_curves"] = tables["learning_curves"].iloc[0:0]
    figures, skipped = build_figures(tables)
    assert set(skipped) == {"learning_curves", "sensitivity", "ablation_effects"}
    assert "learning_curves table is absent or has no rows" in skipped["learning_curves"]
    assert "success_rates" in figures


def test_invalid_selections_are_skipped_instead_of_aborting(summary_tables: Tables) -> None:
    figures, skipped = build_figures(summary_tables, "no_such_condition")
    assert set(figures) == {"sensitivity", "ablation_effects"}
    assert "unknown condition 'no_such_condition'" in skipped["success_rates"]


def test_figures_can_be_selected_by_name(summary_tables: Tables) -> None:
    figures, skipped = build_figures(summary_tables, names=["degradation"])
    assert list(figures) == ["degradation"]
    assert skipped == {}
    with pytest.raises(ValueError, match=r"unknown figures \['nope'\]"):
        build_figures(summary_tables, names=["nope"])
