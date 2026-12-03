from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from analysis_data import populate, write_run

from aero_rlmpc.evaluation.manifest import STATUS_INTERRUPTED
from aero_rlmpc.experiments import experiment_config_from_config
from aero_rlmpc.experiments.analysis import (
    AnalysisSettings,
    analysis_tables,
    analyze_experiment,
    threshold_table,
)
from aero_rlmpc.experiments.report import EMPTY, format_cell, markdown_table
from aero_rlmpc.experiments.runner import Plan, build_plan, write_experiment_manifest

Mapper = Callable[..., dict[str, Any]]
SETTINGS = AnalysisSettings(n_bootstrap=100, n_permutations=100)
SPLITS = {"id_test": 8, "ood_wind": 8, "ood_atmos": 8, "ood_combined": 8, "calm_nominal": 8}
HYBRID = ("hybrid",)


def pilot_plan(configs: Path, root: Path, experiment_mapping: Mapper, **changes: Any) -> Plan:
    document = experiment_mapping(
        kind="pilot",
        name="pilot",
        evaluation__splits={"validation": 20},
        training__seeds={"start": 0, "count": 3},
        **{"ablations": {"rho_beta": [0.1, 0.5]}, **changes},
    )
    return build_plan(experiment_config_from_config(document), root, configs)


def fill_pilot(root: Path, success: dict[str, float], seeds: tuple[int, ...] = (0, 1, 2)) -> None:
    for condition, rate in success.items():
        populate(
            root,
            condition,
            {"validation": 20},
            controllers=HYBRID,
            seeds=seeds,
            quality={"hybrid": {"success": rate}},
            curves=False,
        )


def test_pilot_selection_prefers_the_smaller_rho_beta_within_the_tie_band(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = pilot_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    fill_pilot(tmp_path, {"nominal": 0.8, "rho_beta=0.1": 0.75, "rho_beta=0.5": 0.85})
    tables = analysis_tables(plan, SETTINGS)
    selection = tables["pilot_selection"]
    assert list(selection["rho_beta"]) == [0.1, 0.3, 0.5]
    assert list(selection["condition"]) == ["rho_beta=0.1", "nominal", "rho_beta=0.5"]
    assert (selection["n_training_seeds"] == 3).all()
    assert (selection["n_episodes"] == 20).all()
    best = selection["success_rate"].max()
    half_width = float(
        selection.loc[selection["success_rate"].idxmax(), ["wilson_low", "wilson_high"]]
        .diff()
        .iloc[1]
        / 2
    )
    band = selection["success_rate"] >= best - half_width
    assert list(selection["within_tie_band"]) == list(band)
    assert list(selection["selected"]) == list(
        selection["rho_beta"] == selection["rho_beta"][band].min()
    )
    assert selection["selected"].sum() == 1
    assert "ablation_effects" in tables
    assert "hypothesis_tests" not in tables


def test_pilot_selection_chooses_a_clearly_better_larger_residual(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = pilot_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    fill_pilot(tmp_path, {"nominal": 0.0, "rho_beta=0.1": 0.0, "rho_beta=0.5": 1.0})
    selection = analysis_tables(plan, SETTINGS)["pilot_selection"]
    assert list(selection["selected"]) == [False, False, True]
    assert list(selection["within_tie_band"]) == [False, False, True]


def test_pilot_selection_is_empty_without_validation_results(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = pilot_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    populate(tmp_path, "nominal", {"validation": 20}, controllers=("mpc",))
    assert analysis_tables(plan, SETTINGS)["pilot_selection"].empty


def test_ablation_effects_use_seed_groups_and_describe_single_seeds(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = pilot_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    fill_pilot(tmp_path, {"nominal": 0.8, "rho_beta=0.5": 0.5})
    fill_pilot(tmp_path, {"rho_beta=0.1": 0.9}, seeds=(0,))
    effects = analysis_tables(plan, SETTINGS)["ablation_effects"]
    grouped = effects[effects["condition"] == "rho_beta=0.5"]
    assert set(grouped["procedure"]) == {"mann_whitney_u_across_seeds"}
    assert (grouped["n_training_seeds"] == 3).all()
    assert (grouped["n_training_seeds_nominal"] == 3).all()
    assert grouped["note"].str.startswith("exploratory").all()
    single = effects[effects["condition"] == "rho_beta=0.1"]
    assert set(single["procedure"]) == {"difference_of_seed_means"}
    assert single["p_value"].isna().all()
    assert (single["n_training_seeds"] == 1).all()
    assert set(effects["factor"]) == {"rho_beta"}
    assert set(effects["level"]) == {"0.1", "0.5"}


def test_ablation_effects_compare_episode_level_controllers_and_skip_missing_nominal(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    document = experiment_mapping(
        kind="ablations", ablations={"horizon": [10]}, training__seeds={"start": 0, "count": 2}
    )
    plan = build_plan(experiment_config_from_config(document), tmp_path, tiny_experiment_configs)
    populate(tmp_path, "nominal", {"id_test": 8}, controllers=("mpc",))
    populate(tmp_path, "horizon=10", {"id_test": 8}, controllers=("mpc", "hybrid"), seeds=(0, 1))
    tables = analysis_tables(plan, SETTINGS)
    effects = tables["ablation_effects"]
    assert set(effects["controller"]) == {"mpc"}
    assert set(effects["procedure"]) == {"sign_flip_permutation_of_mean"}
    assert (effects["n_training_seeds"] == 0).all()
    assert (effects["n_episodes"] == 8).all()
    assert "pilot_selection" not in tables


def sensitivity_plan(configs: Path, root: Path, source: Path) -> Plan:
    document = {
        "name": "sens",
        "kind": "sensitivity",
        "description": "sweeps",
        "source": "tiny",
        "controllers": ["baseline", "mpc"],
        "evaluation": {"splits": {"id_test": 8}},
        "analysis": {"success_threshold": 0.5},
        "sensitivity": {
            "thresholds": {"v_soft": [0.05, 0.2], "d_pad": [0.025, 0.1]},
            "max_thrust": [1.5],
            "drag_scale": [1.5],
        },
    }
    return build_plan(experiment_config_from_config(document), root, configs, source)


@pytest.fixture
def sensitivity(
    tiny_experiment_configs: Path, tmp_path: Path
) -> tuple[Plan, dict[str, pd.DataFrame]]:
    source = tmp_path / "source"
    populate(source, "nominal", SPLITS)
    plan = sensitivity_plan(tiny_experiment_configs, tmp_path / "out", source)
    for condition in plan.conditions:
        populate(
            tmp_path / "out",
            condition.name,
            {"id_test": 8},
            controllers=("baseline", "mpc"),
            quality={"mpc": {"success": 0.5 if condition.factor else 0.9}},
        )
    return plan, analysis_tables(plan, SETTINGS)


def test_sweeps_report_the_change_against_the_nominal_plant(
    sensitivity: tuple[Plan, dict[str, pd.DataFrame]],
) -> None:
    _, tables = sensitivity
    sweeps = tables["sensitivity_sweeps"]
    assert list(dict.fromkeys(sweeps["condition"])) == [
        "nominal",
        "max_thrust=1.5",
        "drag_scale=1.5",
    ]
    nominal = sweeps[sweeps["condition"] == "nominal"]
    assert (nominal["success_change_vs_nominal"] == 0.0).all()
    assert nominal["factor"].isna().all()
    stressed = sweeps[(sweeps["condition"] == "max_thrust=1.5") & (sweeps["controller"] == "mpc")]
    assert stressed["success_change_vs_nominal"].iloc[0] == pytest.approx(
        stressed["success_rate"].iloc[0]
        - nominal[nominal["controller"] == "mpc"]["success_rate"].iloc[0]
    )
    assert set(stressed["factor"]) == {"max_thrust"}
    assert set(stressed["level"]) == {"1.5"}
    assert (sweeps["n_episodes"] == 8).all()
    assert "n_training_seeds" in sweeps


def test_threshold_rescoring_is_monotone_and_ranks_controllers(
    sensitivity: tuple[Plan, dict[str, pd.DataFrame]],
) -> None:
    _, tables = sensitivity
    table = tables["sensitivity_thresholds"]
    assert len(table) == 4 * 4 * 5
    assert set(table["controller"]) == {"baseline", "mpc", "ppo", "hybrid"}
    learned = table[table["controller"] == "ppo"]
    assert (learned["n_training_seeds"] == 4).all()
    assert learned["seed_sd"].notna().all()
    plain = table[table["controller"] == "mpc"]
    assert (plain["n_training_seeds"] == 0).all()
    assert plain["seed_sd"].isna().all()
    for _, part in table.groupby(["controller", "split", "d_pad"]):
        ordered = part.sort_values("v_soft")["success_rate"]
        assert ordered.is_monotonic_increasing
    assert table["rank"].min() == 1
    assert table["rank"].max() <= 4
    assert (table["n_episodes"] == 8).all()


def test_threshold_table_is_empty_without_source_results(
    sensitivity: tuple[Plan, dict[str, pd.DataFrame]],
) -> None:
    plan, _ = sensitivity
    assert threshold_table({}, plan.config, plan.config_dir).empty


def test_analysis_writes_tables_environment_and_report(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    document = experiment_mapping(
        training__seeds={"start": 0, "count": 4}, evaluation__splits=SPLITS
    )
    plan = build_plan(
        experiment_config_from_config(document), tmp_path / "raw", tiny_experiment_configs
    )
    populate(tmp_path / "raw", "nominal", SPLITS)
    write_run(tmp_path / "raw", "nominal", "ppo", 3, [0.0, 0.2], status=STATUS_INTERRUPTED)
    write_experiment_manifest(plan)
    written = analyze_experiment(plan, tmp_path / "summaries", SETTINGS)
    assert (tmp_path / "summaries" / "hypothesis_tests.csv").is_file()
    assert set(written) == {
        "success_rates",
        "failure_categories",
        "descriptive",
        "comparisons",
        "per_seed_tests",
        "learning_efficiency",
        "learning_curves",
        "compute",
        "hypothesis_tests",
        "environment",
        "report",
    }
    for name, path in written.items():
        assert path.is_file(), name
    csv = pd.read_csv(written["success_rates"], encoding="utf-8")
    assert {"n_training_seeds", "n_episodes"} <= set(csv.columns)
    report = written["report"].read_text(encoding="utf-8")
    assert report.startswith("# Experiment report: tiny")
    assert "Budget decision: `target`" in report
    assert "INCOMPLETE training runs (1)" in report
    assert "`nominal/ppo` seed 3: interrupted at" in report
    assert "## Confirmatory hypotheses H1 to H5" in report
    assert "H5 is tested only when" in report
    assert "## C1 versus C2 (paired episodes, level L2)" in report
    assert "Smallest exact two-sided p-value attainable" in report
    assert "bootstrap replicates 100, permutations 100" in report
    assert "[pending" not in report
    assert "\r" not in report


def test_report_without_a_manifest_and_for_other_kinds(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = pilot_plan(tiny_experiment_configs, tmp_path / "raw", experiment_mapping)
    fill_pilot(tmp_path / "raw", {"nominal": 0.8, "rho_beta=0.1": 0.8, "rho_beta=0.5": 0.8})
    written = analyze_experiment(plan, tmp_path / "pilot_summary", SETTINGS)
    report = written["report"].read_text(encoding="utf-8")
    assert "experiment manifest was not found" in report
    assert "Pilot selection of rho_beta" in report
    assert "Ablation effects against the nominal condition" in report
    assert "Confirmatory hypotheses" not in report


def test_sensitivity_report_names_its_source(tiny_experiment_configs: Path, tmp_path: Path) -> None:
    source = tmp_path / "source"
    populate(source, "nominal", SPLITS)
    plan = sensitivity_plan(tiny_experiment_configs, tmp_path / "out", source)
    for condition in plan.conditions:
        populate(tmp_path / "out", condition.name, {"id_test": 8}, controllers=("baseline",))
    write_experiment_manifest(plan)
    report = analyze_experiment(plan, tmp_path / "summary", SETTINGS)["report"].read_text(
        encoding="utf-8"
    )
    assert "Evaluates the frozen runs of experiment `tiny` without retraining." in report
    assert "Sensitivity sweeps (ID-test seeds)" in report
    assert "Threshold re-scoring of the main results" in report


def test_markdown_helpers_format_missing_values_and_empty_tables() -> None:
    assert format_cell(None) == "-"
    assert format_cell(math.nan) == "-"
    assert format_cell(pd.NA) == "-"
    assert format_cell(True) == "yes"
    assert format_cell(False) == "no"
    assert format_cell(0.123456) == "0.1235"
    assert format_cell(7) == "7"
    assert format_cell("text") == "text"
    frame = pd.DataFrame({"a": [1, 2], "b": [0.5, None], "c": ["x", "y"]})
    assert markdown_table(frame, ["a", "b"]).splitlines() == [
        "| a | b |",
        "| --- | --- |",
        "| 1 | 0.5 |",
        "| 2 | - |",
    ]
    assert markdown_table(frame.iloc[0:0], ["a"]) == EMPTY


def test_pilot_selection_ignores_conditions_that_vary_other_factors(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = pilot_plan(
        tiny_experiment_configs,
        tmp_path,
        experiment_mapping,
        ablations={"rho_beta": [0.1], "clip_range": [0.1]},
    )
    fill_pilot(tmp_path, {"nominal": 0.8, "rho_beta=0.1": 0.8, "clip_range=0.1": 1.0})
    selection = analysis_tables(plan, SETTINGS)["pilot_selection"]
    assert list(selection["condition"]) == ["rho_beta=0.1", "nominal"]
