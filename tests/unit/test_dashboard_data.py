from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pandas as pd
import pytest

from aero_rlmpc.experiments.analysis import SUCCESS_COLUMNS
from aero_rlmpc.utils import ConfigError
from aero_rlmpc.visualization.dashboard_data import (
    FAILURE_DISPLAY,
    METRIC_DISPLAY,
    NO_RESULTS_MESSAGE,
    PAGE_FIGURES,
    REQUIRED_TABLES,
    STATISTICS_DISPLAY,
    SUCCESS_DISPLAY,
    TABLE_COLUMNS,
    TRAINING_DISPLAY,
    ExperimentData,
    comparison_rows,
    discover_experiments,
    failure_rows,
    filter_condition,
    load_experiment,
    metric_rows,
    overview,
    read_table,
    statistics_rows,
    success_rows,
    training_rows,
    trajectory_files,
    trajectory_index,
    trajectory_stem,
)
from aero_rlmpc.visualization.figure_set import FIGURE_SPECS


@pytest.fixture
def copy(summary_dir: Path, tmp_path: Path) -> Path:
    target = tmp_path / "copy"
    shutil.copytree(summary_dir, target)
    return target


def test_loads_every_written_table_with_environment_and_report(summary_dir: Path) -> None:
    data = load_experiment(summary_dir)
    assert data.name == "tiny"
    assert set(data.tables) == {path.stem for path in summary_dir.glob("*.csv")}
    assert data.environment is not None
    assert data.report is not None
    assert data.report.startswith("# Experiment report")
    assert data.conditions == ("nominal",)
    assert data.controllers == ("baseline", "mpc", "ppo", "hybrid")
    assert data.splits == ("id_test", "ood_wind", "ood_atmos", "ood_combined")
    assert data.has("success_rates")
    assert not data.has("pilot_selection")
    assert tuple(data.tables["compute"].columns) == TABLE_COLUMNS["compute"]


def test_nominal_condition_is_listed_first(copy: Path) -> None:
    table = pd.read_csv(copy / "success_rates.csv")
    other = table.assign(condition="rho_beta=0.1")
    pd.concat([other, table]).to_csv(copy / "success_rates.csv", index=False)
    assert load_experiment(copy).conditions == ("nominal", "rho_beta=0.1")


def test_missing_directory_and_tables_are_reported(copy: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="summary directory not found"):
        load_experiment(tmp_path / "nowhere")
    (copy / "compute.csv").unlink()
    with pytest.raises(ConfigError, match=r"missing summary tables \['compute'\]"):
        load_experiment(copy)


def test_malformed_tables_are_rejected(copy: Path) -> None:
    path = copy / "success_rates.csv"
    header = ",".join(SUCCESS_COLUMNS)
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="columns must be"):
        load_experiment(copy)
    path.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot read the success_rates table"):
        load_experiment(copy)
    path.write_text('a,b\n"unterminated,2\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot read the success_rates table"):
        load_experiment(copy)
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ConfigError, match="cannot read the success_rates table"):
        load_experiment(copy)
    path.write_text(header + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"tables \['success_rates'\] have no rows"):
        load_experiment(copy)


def test_malformed_environment_record_is_rejected(copy: Path) -> None:
    (copy / "environment.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot read the environment record"):
        load_experiment(copy)
    (copy / "environment.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be a JSON object"):
        load_experiment(copy)


def test_environment_and_report_are_optional(copy: Path) -> None:
    (copy / "environment.json").unlink()
    (copy / "report.md").unlink()
    data = load_experiment(copy)
    assert data.environment is None
    assert data.report is None
    assert overview(data).hardware is None


def test_read_table_rejects_unknown_names(summary_dir: Path) -> None:
    with pytest.raises(ValueError, match="unknown table 'nope'"):
        read_table(summary_dir / "compute.csv", "nope")
    assert set(REQUIRED_TABLES) <= set(TABLE_COLUMNS)


def test_discover_experiments_lists_only_directories_with_results(
    summary_dir: Path, tmp_path: Path
) -> None:
    root = tmp_path / "summaries"
    shutil.copytree(summary_dir, root / "main")
    (root / "empty").mkdir()
    (root / "baseline_tuning.csv").write_text("a\n1\n", encoding="utf-8")
    assert discover_experiments(root) == ("main",)
    assert discover_experiments(tmp_path / "missing") == ()


def test_overview_summarizes_budget_and_provenance(summary_dir: Path) -> None:
    data = load_experiment(summary_dir)
    info = overview(data)
    assert info.name == "tiny"
    assert info.n_training_seeds == {"baseline": 0, "mpc": 0, "ppo": 3, "hybrid": 3}
    assert info.n_episodes == {split: 6 for split in data.splits}
    assert info.training_runs == 6
    assert info.training_steps == 6 * 1000
    assert info.incomplete_runs == 0
    assert info.cpu_hours is not None
    assert info.hardware is not None
    assert "cpu_count" in info.hardware
    assert info.git_commit is None
    assert "python" in info.packages


def test_overview_handles_string_hardware_and_missing_totals(summary_dir: Path) -> None:
    data = load_experiment(summary_dir)
    compute = data.tables["compute"]
    changed = dataclasses.replace(
        data,
        environment={"hardware": "a laptop", "git_commit": "abc", "git_dirty": False},
        tables={**data.tables, "compute": compute[compute["kind"] != "total"]},
    )
    info = overview(changed)
    assert info.hardware == "a laptop"
    assert info.cpu_hours is None
    assert (info.git_commit, info.git_dirty, dict(info.packages)) == ("abc", False, {})


def test_overview_counts_incomplete_training_runs(summary_dir: Path) -> None:
    data = load_experiment(summary_dir)
    compute = data.tables["compute"].copy()
    first = compute.index[compute["kind"] == "training"][0]
    compute.loc[first, "status"] = "interrupted"
    compute.loc[first, "steps"] = None
    changed = dataclasses.replace(data, tables={**data.tables, "compute": compute})
    info = overview(changed)
    assert info.incomplete_runs == 1
    assert info.training_steps == 5 * 1000


def test_condition_filtering_and_comparison_rows(summary_dir: Path) -> None:
    data = load_experiment(summary_dir)
    rows = filter_condition(data.tables["success_rates"], "nominal")
    assert len(rows) == len(data.tables["success_rates"])
    assert filter_condition(data.tables["success_rates"], "other").empty
    primary = comparison_rows(data, "nominal")
    assert not primary.empty
    assert set(primary["role"]) == {"primary"}
    assert comparison_rows(data, "nominal", "exploratory")["role"].eq("exploratory").all()
    bare = ExperimentData("x", Path("."), {"success_rates": data.tables["success_rates"]})
    assert comparison_rows(bare, "nominal").empty
    assert list(comparison_rows(bare, "nominal").columns) == list(TABLE_COLUMNS["comparisons"])


def test_statistics_rows_are_none_without_hypothesis_tests(summary_dir: Path) -> None:
    data = load_experiment(summary_dir)
    rows = statistics_rows(data)
    assert rows is not None
    assert {"H1:id_test"} <= set(rows["test_id"])
    bare = ExperimentData("x", Path("."), {"success_rates": data.tables["success_rates"]})
    assert statistics_rows(bare) is None


def test_trajectory_stems_are_stable_and_validated() -> None:
    assert trajectory_stem("xz", "id_test", 100_001) == "trajectory_xz_id_test_seed100001"
    assert trajectory_stem("series", "ood_wind", 3) == "trajectory_series_ood_wind_seed3"
    assert trajectory_stem("gif", "id_test", 3) == "replay_id_test_seed3"
    with pytest.raises(ValueError, match="kind must be one of"):
        trajectory_stem("mp4", "id_test", 1)
    with pytest.raises(ValueError, match="split must be alphanumeric"):
        trajectory_stem("xz", "id/test", 1)


@pytest.mark.parametrize("seed", [-1, 1.9, True, "7"])
def test_trajectory_stems_reject_seeds_that_could_not_be_found_again(seed: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        trajectory_stem("xz", "id_test", seed)  # type: ignore[arg-type]


def test_trajectory_stems_round_trip_through_discovery(tmp_path: Path) -> None:
    for kind, suffix in (("xz", "png"), ("series", "png"), ("gif", "gif")):
        (tmp_path / f"{trajectory_stem(kind, 'ood_wind', 200_007)}.{suffix}").write_bytes(b"x")
    found = trajectory_files(tmp_path)
    assert {(item.kind, item.split, item.episode_seed) for item in found} == {
        ("xz", "ood_wind", 200_007),
        ("series", "ood_wind", 200_007),
        ("gif", "ood_wind", 200_007),
    }


def test_trajectory_files_are_indexed_by_split_and_seed(tmp_path: Path) -> None:
    names = [
        "trajectory_xz_ood_wind_seed200001.png",
        "trajectory_series_ood_wind_seed200001.png",
        "replay_ood_wind_seed200001.gif",
        "trajectory_xz_id_test_seed100002.png",
        "trajectory_xz_id_test_seed100001.png",
        "trajectory_xz_custom_seed5.png",
        "trajectory_xz_id_test_seed100001.gif",
        "success_rates.png",
        "notes.txt",
    ]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    files = trajectory_files(tmp_path)
    assert len(files) == 6
    index = trajectory_index(files)
    assert list(index) == [
        ("id_test", 100001),
        ("id_test", 100002),
        ("ood_wind", 200001),
        ("custom", 5),
    ]
    assert set(index[("ood_wind", 200001)]) == {"xz", "series", "gif"}
    assert trajectory_files(tmp_path / "nowhere") == ()


def test_messages_and_page_figures_are_consistent() -> None:
    assert NO_RESULTS_MESSAGE == "No experiment results yet — see docs/RUNNING_EXPERIMENTS.md."
    for names in PAGE_FIGURES.values():
        assert set(names) <= set(FIGURE_SPECS)


def test_page_rows_select_display_columns_for_a_condition(summary_dir: Path) -> None:
    data = load_experiment(summary_dir)
    success = success_rows(data, "nominal")
    assert list(success.columns) == list(SUCCESS_DISPLAY)
    assert len(success) == len(data.tables["success_rates"])
    assert success_rows(data, "other").empty
    failures = failure_rows(data, "nominal")
    assert list(failures.columns) == list(FAILURE_DISPLAY)
    assert not failures.empty
    training = training_rows(data, "nominal")
    assert set(training["controller"]) == {"ppo", "hybrid"}
    secondary = metric_rows(data, "nominal", ("secondary",))
    assert list(secondary.columns) == list(METRIC_DISPLAY)
    assert secondary["metric"].str.startswith("touchdown").all()
    both = metric_rows(data, "nominal", ("primary", "secondary"))
    assert {"success", "touchdown_miss"} <= set(both["metric"])


def test_page_rows_are_empty_for_absent_tables(summary_dir: Path) -> None:
    data = load_experiment(summary_dir)
    bare = ExperimentData("x", Path("."), {"success_rates": data.tables["success_rates"]})
    assert training_rows(bare, "nominal").empty
    assert list(training_rows(bare, "nominal").columns) == list(TRAINING_DISPLAY)
    assert failure_rows(bare, "nominal").empty
    assert list(statistics_rows(data).columns) == list(STATISTICS_DISPLAY)
