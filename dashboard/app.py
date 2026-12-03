from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import streamlit as st

from aero_rlmpc.utils import ConfigError
from aero_rlmpc.visualization import (
    FIGURE_SPECS,
    NO_RESULTS_MESSAGE,
    PAGE_FIGURES,
    ExperimentData,
    build_figures,
    discover_experiments,
    load_experiment,
    overview,
    trajectory_files,
    trajectory_index,
)
from aero_rlmpc.visualization.dashboard_data import (
    comparison_rows,
    failure_rows,
    metric_rows,
    statistics_rows,
    success_rows,
    training_rows,
)
from aero_rlmpc.visualization.style import SCREEN_DPI, figure_png

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = Path(os.environ.get("AERO_RLMPC_SUMMARY_ROOT", REPO_ROOT / "results" / "summaries"))
FIGURE_ROOT = Path(os.environ.get("AERO_RLMPC_FIGURE_ROOT", REPO_ROOT / "figures"))
DISCLAIMER = (
    "Educational and non-operational: normalized toy physics and a synthetic atmosphere. "
    "This dashboard only reads committed summary tables and figures; it never trains anything."
)
COUNTS_NOTE = (
    "Every number states n independent training seeds (L1) and n evaluation episodes (L2) "
    "separately; primary outcomes cover all episodes, touchdown-conditional ones are secondary."
)


def show_table(frame, empty: str) -> None:
    if frame is None or len(frame) == 0:
        st.caption(empty)
    else:
        st.dataframe(frame, hide_index=True)


def show_figures(data: ExperimentData, condition: str, page: str) -> None:
    figures, skipped = build_figures(data.tables, condition, PAGE_FIGURES[page])
    for name, figure in figures.items():
        st.subheader(FIGURE_SPECS[name].title)
        st.image(figure_png(figure, SCREEN_DPI))
    for name, reason in skipped.items():
        st.caption(f"{FIGURE_SPECS[name].title}: not available ({reason}).")


def page_overview(data: ExperimentData, condition: str) -> None:
    info = overview(data)
    st.header("Overview")
    columns = st.columns(4)
    columns[0].metric("Conditions", len(info.conditions))
    columns[1].metric("Training runs", info.training_runs)
    columns[2].metric("Training steps completed", f"{info.training_steps:,}")
    columns[3].metric("Incomplete runs", info.incomplete_runs)
    st.write(f"Experiment `{info.name}`; conditions: {', '.join(info.conditions)}.")
    st.markdown(COUNTS_NOTE)
    st.subheader("Independent training seeds per controller")
    st.dataframe(
        [
            {"controller": name, "n_training_seeds": seeds}
            for name, seeds in info.n_training_seeds.items()
        ],
        hide_index=True,
    )
    st.subheader("Evaluation episodes per policy and split")
    st.dataframe(
        [{"split": name, "n_episodes": episodes} for name, episodes in info.n_episodes.items()],
        hide_index=True,
    )
    st.subheader("Hardware and provenance")
    hours = "unknown" if info.cpu_hours is None else f"{info.cpu_hours:.3f}"
    st.write(f"CPU-hours spent: {hours}")
    st.write(f"Hardware: {info.hardware or 'unknown'}")
    st.write(f"Git commit: {info.git_commit or 'unknown'} (dirty: {info.git_dirty})")
    if info.packages:
        st.json(dict(info.packages), expanded=False)
    if data.report is not None:
        with st.expander("Full analysis report"):
            st.markdown(data.report)


def page_comparison(data: ExperimentData, condition: str) -> None:
    st.header("Controller comparison")
    st.markdown(COUNTS_NOTE)
    show_figures(data, condition, "Controller comparison")
    st.subheader("Success rates (Wilson 95% intervals)")
    show_table(success_rows(data, condition), "No success-rate rows.")
    st.subheader("Failure categories")
    show_table(failure_rows(data, condition), "No failure-category rows.")


def page_touchdown(data: ExperimentData, condition: str) -> None:
    st.header("Touchdown errors")
    st.warning(
        "Touchdown-conditional metrics are secondary: they exist only for episodes that touch "
        "down, so comparisons across controllers can be affected by selection bias."
    )
    show_figures(data, condition, "Touchdown errors")
    show_table(metric_rows(data, condition, ("secondary",)), "No touchdown rows.")


def page_tracking(data: ExperimentData, condition: str) -> None:
    st.header("Tracking and effort")
    st.markdown(COUNTS_NOTE)
    show_figures(data, condition, "Tracking & effort")
    show_table(metric_rows(data, condition, ("primary",)), "No primary-metric rows.")


def page_robustness(data: ExperimentData, condition: str) -> None:
    st.header("Robustness")
    show_figures(data, condition, "Robustness")
    for name, title in (
        ("sensitivity_sweeps", "Sensitivity sweeps (exploratory)"),
        ("ablation_effects", "Ablation effects (exploratory)"),
        ("sensitivity_thresholds", "Threshold re-scoring"),
    ):
        if data.has(name):
            st.subheader(title)
            st.dataframe(data.tables[name], hide_index=True)


def page_training(data: ExperimentData, condition: str) -> None:
    st.header("Training")
    show_figures(data, condition, "Training")
    st.subheader("Training efficiency per seed")
    show_table(training_rows(data, condition), "No learned controllers were trained.")
    if data.has("pilot_selection"):
        st.subheader("Pilot selection of rho_beta")
        st.dataframe(data.tables["pilot_selection"], hide_index=True)


def page_statistics(data: ExperimentData, condition: str) -> None:
    st.header("Statistics")
    st.markdown(COUNTS_NOTE)
    tests = statistics_rows(data)
    if tests is None:
        st.info(
            "This experiment has no confirmatory hypothesis tests; showing primary comparisons."
        )
        show_table(comparison_rows(data, condition), "No comparison rows.")
        return
    st.markdown(
        "Confirmatory family H1 to H5 with Holm-Bonferroni adjusted p-values; effect sizes and "
        "intervals accompany every p-value. Rows with status `descriptive` or `not_run` are not "
        "part of the family."
    )
    st.dataframe(tests, hide_index=True)


def page_trajectories(data: ExperimentData, condition: str) -> None:
    st.header("Trajectory viewer")
    st.markdown(
        "A single replayed evaluation episode, the same seed for every controller. One episode "
        "illustrates behavior and is not evidence of a difference."
    )
    index = trajectory_index(trajectory_files(FIGURE_ROOT / data.name))
    if not index:
        st.info(
            f"No replayed trajectories in figures/{data.name}. Generate them with "
            "scripts/make_figures.py --trajectory-seed; see docs/RUNNING_EXPERIMENTS.md."
        )
        return
    choice = st.selectbox("Episode", list(index), format_func=lambda key: f"{key[0]} seed {key[1]}")
    for path in index[choice].values():
        st.image(str(path))


PAGES: dict[str, Callable[[ExperimentData, str], None]] = {
    "Overview": page_overview,
    "Controller comparison": page_comparison,
    "Touchdown errors": page_touchdown,
    "Tracking & effort": page_tracking,
    "Robustness": page_robustness,
    "Training": page_training,
    "Statistics": page_statistics,
    "Trajectory viewer": page_trajectories,
}


def main() -> None:
    st.set_page_config(page_title="Aero-RLMPC results", layout="wide")
    st.title("Aero-RLMPC results")
    st.caption(DISCLAIMER)
    experiments = discover_experiments(SUMMARY_ROOT)
    if not experiments:
        st.info(NO_RESULTS_MESSAGE)
        return
    experiment = st.sidebar.selectbox("Experiment", experiments)
    try:
        data = load_experiment(SUMMARY_ROOT / experiment)
    except ConfigError as exc:
        st.error(f"Cannot load `{experiment}`: {exc}")
        return
    condition = st.sidebar.selectbox("Condition", data.conditions)
    page = st.sidebar.radio("Page", list(PAGES))
    PAGES[page](data, condition)


main()
