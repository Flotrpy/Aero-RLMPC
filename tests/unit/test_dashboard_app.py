from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from aero_rlmpc.experiments.analysis import SELECTION_COLUMNS
from aero_rlmpc.visualization import NO_RESULTS_MESSAGE, save_figure, trajectory_stem
from aero_rlmpc.visualization.plots import success_rate_figure

PAGES = (
    "Overview",
    "Controller comparison",
    "Touchdown errors",
    "Tracking & effort",
    "Robustness",
    "Training",
    "Statistics",
    "Trajectory viewer",
)


@pytest.fixture
def roots(summary_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    summaries = tmp_path / "summaries"
    figures = tmp_path / "figures"
    shutil.copytree(summary_dir, summaries / "tiny")
    (figures / "tiny").mkdir(parents=True)
    monkeypatch.setenv("AERO_RLMPC_SUMMARY_ROOT", str(summaries))
    monkeypatch.setenv("AERO_RLMPC_FIGURE_ROOT", str(figures))
    return summaries, figures


@pytest.fixture
def launch(repo_root: Path) -> Callable[[], AppTest]:
    def start() -> AppTest:
        app = AppTest.from_file(str(repo_root / "dashboard" / "app.py"), default_timeout=120)
        return app.run()

    return start


def choose(app: AppTest, page: str) -> AppTest:
    app.sidebar.radio[0].set_value(page)
    return app.run()


def test_without_results_the_app_shows_only_the_no_results_message(
    launch: Callable[[], AppTest], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AERO_RLMPC_SUMMARY_ROOT", str(tmp_path / "missing"))
    app = launch()
    assert not app.exception
    assert [item.value for item in app.info] == [NO_RESULTS_MESSAGE]
    assert not app.metric
    assert not app.dataframe
    assert not app.sidebar.radio


def test_an_empty_summary_root_also_shows_the_message(
    launch: Callable[[], AppTest], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "summaries" / "stray").mkdir(parents=True)
    monkeypatch.setenv("AERO_RLMPC_SUMMARY_ROOT", str(tmp_path / "summaries"))
    assert [item.value for item in launch().info] == [NO_RESULTS_MESSAGE]


def test_overview_reports_counts_from_the_summaries(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    app = launch()
    assert not app.exception
    assert app.title[0].value == "Aero-RLMPC results"
    assert app.sidebar.selectbox[0].options == ["tiny"]
    assert app.sidebar.radio[0].options == list(PAGES)
    assert app.header[0].value == "Overview"
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Conditions"] == "1"
    assert metrics["Training runs"] == "6"
    assert metrics["Training steps completed"] == "6,000"
    assert metrics["Incomplete runs"] == "0"
    assert any("n independent training seeds" in item.value for item in app.markdown)
    assert len(app.dataframe) == 2


@pytest.mark.parametrize("page", PAGES[1:])
def test_every_page_renders_without_errors(
    launch: Callable[[], AppTest], roots: tuple[Path, Path], page: str
) -> None:
    app = choose(launch(), page)
    assert not app.exception
    assert not app.error
    assert app.header[0].value == page.replace("&", "and")


def test_figure_pages_embed_figures_and_tables(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    app = choose(launch(), "Controller comparison")
    assert len(app.get("image")) == 1
    assert len(app.dataframe) == 2


def test_robustness_and_touchdown_pages_embed_their_figures(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    robustness = choose(launch(), "Robustness")
    assert len(robustness.get("image")) == 3
    touchdown = choose(robustness, "Touchdown errors")
    assert len(touchdown.get("image")) == 1
    assert any("selection bias" in item.value for item in touchdown.warning)


def test_statistics_page_lists_hypothesis_tests(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    app = choose(launch(), "Statistics")
    (table,) = app.dataframe
    assert "holm_adjusted" in table.value.columns
    assert {"H1:id_test"} <= set(table.value["test_id"])


def test_statistics_page_falls_back_to_comparisons_without_hypothesis_tests(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    (roots[0] / "tiny" / "hypothesis_tests.csv").unlink()
    app = choose(launch(), "Statistics")
    assert not app.exception
    assert any("no confirmatory hypothesis tests" in item.value for item in app.info)
    assert len(app.dataframe) == 1


def test_missing_optional_tables_are_reported_not_invented(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    for name in ("sensitivity_sweeps", "ablation_effects", "learning_curves", "failure_categories"):
        (roots[0] / "tiny" / f"{name}.csv").unlink()
    (roots[0] / "tiny" / "learning_efficiency.csv").unlink()
    robustness = choose(launch(), "Robustness")
    assert not robustness.exception
    assert any("not available" in item.value for item in robustness.caption)
    training = choose(robustness, "Training")
    assert any(item.value == "No learned controllers were trained." for item in training.caption)
    comparison = choose(training, "Controller comparison")
    assert any(item.value == "No failure-category rows." for item in comparison.caption)


def test_trajectory_viewer_shows_replays_of_the_selected_episode(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    app = choose(launch(), "Trajectory viewer")
    assert any("No replayed trajectories in figures/tiny" in item.value for item in app.info)
    figure = success_rate_figure(pd.read_csv(roots[0] / "tiny" / "success_rates.csv"))
    for seed in (100001, 100002):
        for kind in ("xz", "series"):
            save_figure(figure, roots[1] / "tiny" / trajectory_stem(kind, "id_test", seed), ["png"])
    shown = choose(app, "Trajectory viewer")
    assert not shown.exception
    assert (
        shown.selectbox[0].options == ["('id_test', 100001)", "('id_test', 100002)"]
        or len(shown.selectbox[0].options) == 2
    )
    assert len(shown.get("image")) == 2


def test_unreadable_summaries_show_an_error(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    (roots[0] / "tiny" / "success_rates.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    app = launch()
    assert not app.exception
    assert any("Cannot load `tiny`" in item.value for item in app.error)
    assert not app.metric


def test_overview_without_environment_or_report_says_unknown(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    (roots[0] / "tiny" / "environment.json").unlink()
    (roots[0] / "tiny" / "report.md").unlink()
    app = launch()
    assert not app.exception
    assert any(item.value == "Hardware: unknown" for item in app.markdown)
    assert not app.expander
    assert not app.json


def test_training_page_lists_the_pilot_selection_when_present(
    launch: Callable[[], AppTest], roots: tuple[Path, Path]
) -> None:
    selection = pd.DataFrame(
        [["0.1", "nominal", 3, 6, 0.8, 0.5, 0.9, True, True]], columns=list(SELECTION_COLUMNS)
    )
    selection.to_csv(roots[0] / "tiny" / "pilot_selection.csv", index=False)
    app = choose(launch(), "Training")
    assert not app.exception
    assert any(item.value == "Pilot selection of rho_beta" for item in app.subheader)
