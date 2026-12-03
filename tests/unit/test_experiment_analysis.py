from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from analysis_data import LEARNED, populate, synthetic_frame, write_evaluation, write_run

from aero_rlmpc.evaluation.manifest import STATUS_INTERRUPTED
from aero_rlmpc.evaluation.statistics import holm_bonferroni, seed_paired_comparison
from aero_rlmpc.experiments import experiment_config_from_config
from aero_rlmpc.experiments.analysis import (
    COMPARISON_COLUMNS,
    TIER_ORDER,
    AnalysisSettings,
    Results,
    analysis_tables,
    environment_record,
    load_frames,
    load_results,
    load_runs,
    paired_rows,
)
from aero_rlmpc.experiments.layout import EVALUATION_DIR, RUNS_DIR, run_dir_for, write_json
from aero_rlmpc.experiments.runner import Plan, build_plan, write_experiment_manifest
from aero_rlmpc.utils import ConfigError

Mapper = Callable[..., dict[str, Any]]
SPLITS = {"id_test": 8, "ood_wind": 8, "ood_atmos": 8, "ood_combined": 8, "calm_nominal": 8}
SETTINGS = AnalysisSettings(n_bootstrap=200, n_permutations=200)
SEEDS = {"start": 0, "count": 4}


def main_plan(configs: Path, root: Path, experiment_mapping: Mapper, **changes: Any) -> Plan:
    document = experiment_mapping(
        training__seeds=SEEDS,
        evaluation__splits=changes.pop("splits", SPLITS),
        **changes,
    )
    return build_plan(experiment_config_from_config(document), root, configs)


@pytest.fixture(scope="module")
def main(
    tiny_experiment_configs: Path,
    tmp_path_factory: pytest.TempPathFactory,
    experiment_mapping: Mapper,
) -> tuple[Plan, dict[str, pd.DataFrame], Path]:
    root = tmp_path_factory.mktemp("analysis") / "raw"
    plan = main_plan(tiny_experiment_configs, root, experiment_mapping)
    populate(root, "nominal", SPLITS)
    return plan, analysis_tables(plan, SETTINGS), root


def test_every_table_states_training_seeds_and_episodes_separately(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    assert set(tables) == {
        "success_rates",
        "failure_categories",
        "descriptive",
        "comparisons",
        "per_seed_tests",
        "learning_efficiency",
        "learning_curves",
        "compute",
        "hypothesis_tests",
    }
    for name, frame in tables.items():
        assert {"n_training_seeds", "n_episodes"} <= set(frame.columns), name
        assert len(frame) > 0, name


def test_success_table_reports_wilson_intervals_per_policy(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    table = tables["success_rates"]
    assert len(table) == 5 + 5 + 2 * 4 * 5
    episode = table[table["level"] == "episode"]
    assert set(episode["controller"]) == {"baseline", "mpc"}
    assert episode["training_seed"].isna().all()
    assert (episode["n_training_seeds"] == 0).all()
    seed = table[table["level"] == "seed"]
    assert set(seed["training_seed"]) == {0, 1, 2, 3}
    assert (seed["n_training_seeds"] == 4).all()
    assert (table["n_episodes"] == 8).all()
    assert (table["wilson_low"] <= table["rate"]).all()
    assert (table["rate"] <= table["wilson_high"]).all()
    assert (table["rate"] == table["successes"] / table["n_episodes"]).all()


def test_failure_categories_sum_to_the_pooled_episodes(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    table = tables["failure_categories"]
    grouped = table.groupby(["controller", "split"])
    assert np.allclose(grouped["fraction"].sum(), 1.0)
    assert (grouped["count"].sum() == grouped["n_pooled_episodes"].first()).all()
    learned = table[table["controller"] == "hybrid"]
    assert (learned["n_pooled_episodes"] == 32).all()
    assert (learned["n_episodes"] == 8).all()
    assert set(table["category"]) <= {"none", "hard_touchdown", "timeout"}


def test_descriptive_table_puts_primary_metrics_first_and_counts_exclusions(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    table = tables["descriptive"]
    tiers = list(table["tier"])
    assert tiers == sorted(tiers, key=TIER_ORDER.index)
    assert tiers[0] == "primary"
    assert set(tiers) == set(TIER_ORDER)
    secondary = table[table["tier"] == "secondary"]
    assert (secondary["n_excluded"] == secondary["n_pooled_episodes"] - secondary["n_valid"]).all()
    assert (secondary["n_excluded"] > 0).any()
    primary = table[table["tier"] == "primary"]
    assert (primary["n_excluded"] == 0).all()
    assert set(primary["metric"]) >= {"success", "terminal_miss", "terminal_speed"}
    learned = table[(table["controller"] == "ppo") & (table["metric"] == "terminal_miss")]
    assert learned["seed_mean"].notna().all()
    assert (learned["seed_ci_low"] <= learned["seed_mean"]).all()
    assert (learned["n_training_seeds"] == 4).all()
    plain = table[table["controller"].isin(["baseline", "mpc"])]
    assert plain["seed_mean"].isna().all()
    assert (plain["n_training_seeds"] == 0).all()
    diagnostic = table[table["tier"] == "diagnostic"]
    assert set(diagnostic["controller"]) == {"mpc", "hybrid"}
    assert "residual_mean_throttle" not in set(
        diagnostic[diagnostic["controller"] == "mpc"]["metric"]
    )


def test_c1_versus_c2_follows_the_mean_estimand_with_sensitivity_analyses(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    table = tables["comparisons"]
    assert tuple(table.columns) == COMPARISON_COLUMNS
    episode = table[table["comparison"] == "baseline_vs_mpc"]
    assert set(episode["level"]) == {"L2"}
    assert (episode["n_episodes"] == 8).all()
    assert (episode["n_training_seeds"] == 0).all()
    success = episode[episode["metric"] == "success"]
    assert set(success["procedure"]) == {"mcnemar_exact"}
    assert success["note"].str.contains("discordant=").all()
    miss = episode[(episode["metric"] == "terminal_miss") & (episode["split"] == "id_test")]
    assert list(miss["procedure"]) == [
        "sign_flip_permutation_of_mean",
        "paired_t_test",
        "wilcoxon_signed_rank_pratt",
        "trimmed_mean_sign_flip_permutation",
    ]
    assert list(miss["role"]) == ["primary", "sensitivity", "sensitivity", "sensitivity"]
    assert (miss["estimand"] == "mean").all()
    assert miss["zero_fraction"].iloc[0] == 0.0
    assert miss["skewness"].notna().iloc[0]
    secondary = episode[episode["role"] == "secondary"]
    assert set(secondary["metric"]) == {"touchdown_miss", "touchdown_speed", "touchdown_abs_theta"}
    assert (secondary["n_pairs"] + secondary["n_excluded_pairs"] == 8).all()
    assert (secondary["n_excluded_pairs"] > 0).any()
    assert secondary["first_missing_only"].notna().all()
    assert secondary["note"].str.contains("selection bias").all()


def test_learned_comparisons_use_seeds_as_the_unit(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    table = tables["comparisons"]
    for comparison in ("hybrid_vs_mpc", "hybrid_vs_baseline", "ppo_vs_mpc", "ppo_vs_baseline"):
        rows = table[(table["comparison"] == comparison) & (table["metric"] == "terminal_miss")]
        assert set(rows["level"]) == {"L1"}
        assert (rows["n_training_seeds"] == 4).all()
        assert (rows["n_episodes"] == 8).all()
        primary = rows[rows["role"] == "primary"]
        assert set(primary["procedure"]) == {"seed_sign_flip_permutation"}
        assert np.allclose(primary["min_attainable_p"], 0.125)
        assert set(rows["procedure"]) == {
            "seed_sign_flip_permutation",
            "wilcoxon_signed_rank_pratt_across_seeds",
            "two_stage_hierarchical_bootstrap",
        }
    groups = table[table["comparison"] == "hybrid_vs_ppo"]
    primary = groups[groups["role"] == "primary"]
    assert set(primary["procedure"]) == {"mann_whitney_u_across_seeds"}
    assert (primary["n_training_seeds"] == 4).all()
    assert (primary["n_training_seeds_second"] == 4).all()
    assert set(groups["procedure"]) == {
        "mann_whitney_u_across_seeds",
        "welch_t_across_seeds",
        "two_stage_hierarchical_bootstrap",
    }
    assert groups["note"].dropna().str.contains("not a conservative bound").all()


def test_per_seed_tests_are_descriptive_mcnemar_rows(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    table = tables["per_seed_tests"]
    assert len(table) == 2 * 2 * 4 * 5
    assert set(table["reference"]) == {"mpc", "baseline"}
    assert (table["discordant"] == table["controller_only"] + table["reference_only"]).all()
    assert table["p_value"].between(0.0, 1.0).all()
    assert (table["n_training_seeds"] == 4).all()


def test_hypotheses_h1_to_h5_follow_the_specification(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    plan, tables, root = main
    table = tables["hypothesis_tests"]
    assert list(table["test_id"]) == [
        "H1:id_test",
        "H1:ood_wind",
        "H2",
        "H2s",
        "H3:steps_to_threshold",
        "H3:auc",
        "H4:terminal_miss.sd",
        "H4:terminal_miss.iqr",
        "H4:terminal_speed.sd",
        "H4:terminal_speed.iqr",
        "H5",
    ]
    assert (table["level"] == "L1").all()
    assert (table["n_training_seeds"] == 4).all()
    assert set(table["status"]) == {"ok", "descriptive"}
    results = load_results(plan.config, root, plan)
    rates = np.mean(results.matrix("nominal", "hybrid", "id_test", "success"), axis=1)
    reference = float(np.mean(results.vector("nominal", "mpc", "id_test", "success")))
    expected = seed_paired_comparison(rates, reference, 0, n_bootstrap=50, n_permutations=50)
    h1 = table[table["test_id"] == "H1:id_test"].iloc[0]
    assert h1["estimate"] == pytest.approx(expected.mean_difference)
    assert h1["p_value"] == pytest.approx(expected.sign_flip_p_value)
    assert h1["n_episodes"] == 8
    assert h1["min_attainable_p"] == pytest.approx(0.125)
    h2 = table[table["test_id"] == "H2"].iloc[0]
    assert h2["procedure"] == "mann_whitney_u_across_seeds"
    assert h2["n_training_seeds_second"] == 4
    assert "Welch" in h2["note"]
    h3 = table[table["test_id"] == "H3:steps_to_threshold"].iloc[0]
    assert "censored seeds: hybrid 0, ppo 0" in h3["note"]
    assert h3["split"] == "validation"
    assert h3["n_episodes"] == 5


def test_holm_is_applied_over_the_confirmatory_rows_only(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    table = tables["hypothesis_tests"]
    family = table[table["confirmatory"].astype(bool) & (table["status"] == "ok")]
    assert len(family) == 9
    expected = holm_bonferroni(family["p_for_holm"].to_numpy(dtype=float))
    assert list(family["holm_adjusted"].astype(float)) == pytest.approx(list(expected.adjusted))
    assert list(family["rejected"].astype(bool)) == list(expected.rejected)
    outside = table.drop(family.index)
    assert outside["holm_adjusted"].isna().all()
    assert outside["rejected"].isna().all()
    assert (family["holm_adjusted"].astype(float) >= family["p_value"]).all()
    h2s = table[table["test_id"] == "H2s"].iloc[0]
    assert not h2s["confirmatory"]


def test_h5_is_descriptive_without_a_justified_margin(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    row = tables["hypothesis_tests"].query("test_id == 'H5'").iloc[0]
    assert row["status"] == "descriptive"
    assert not row["confirmatory"]
    assert math.isnan(row["p_value"])
    assert math.isnan(row["p_for_holm"])
    assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
    assert "no non-inferiority margin was justified" in row["note"]
    assert row["procedure"] == "seed_level_difference_with_bootstrap_interval"


def test_h5_is_a_confirmatory_test_when_a_justified_margin_is_supplied(
    tiny_experiment_configs: Path,
    tmp_path: Path,
    experiment_mapping: Mapper,
) -> None:
    margin = {"margin": 0.2, "justification": "documented in FROZEN_CONFIG"}
    plan = main_plan(
        tiny_experiment_configs, tmp_path, experiment_mapping, analysis__non_inferiority=margin
    )
    populate(tmp_path, "nominal", SPLITS, quality={"hybrid": {"violation": 0.05}})
    table = analysis_tables(plan, SETTINGS)["hypothesis_tests"]
    row = table.query("test_id == 'H5'").iloc[0]
    assert row["status"] == "ok"
    assert row["confirmatory"]
    assert row["procedure"] == "seed_level_noninferiority_sign_flip"
    assert 0.0 <= row["p_value"] <= 1.0
    assert row["p_for_holm"] == pytest.approx(min(1.0, 2.0 * row["p_value"]))
    assert "documented in FROZEN_CONFIG" in row["note"]
    assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
    assert row["min_attainable_p"] == pytest.approx(0.0625)
    assert row["holm_adjusted"] >= row["p_for_holm"]
    assert len(table[table["confirmatory"].astype(bool) & (table["status"] == "ok")]) == 10


def test_negative_margin_shift_gives_a_one_sided_p_above_one_half(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    margin = {"margin": 0.01, "justification": "tiny"}
    plan = main_plan(
        tiny_experiment_configs, tmp_path, experiment_mapping, analysis__non_inferiority=margin
    )
    populate(
        tmp_path,
        "nominal",
        SPLITS,
        quality={"hybrid": {"violation": 1.0}, "mpc": {"violation": 0.0}},
    )
    row = analysis_tables(plan, SETTINGS)["hypothesis_tests"].query("test_id == 'H5'").iloc[0]
    assert row["estimate"] > 0.01
    assert row["p_value"] > 0.5


def test_missing_controllers_and_splits_are_reported_as_not_run(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    splits = {"id_test": 8, "calm_nominal": 8}
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping, splits=splits)
    populate(tmp_path, "nominal", splits, controllers=("baseline", "mpc", "hybrid"))
    table = analysis_tables(plan, SETTINGS)["hypothesis_tests"].set_index("test_id")
    assert table.loc["H1:id_test", "status"] == "ok"
    assert (
        table.loc["H1:ood_wind", "status"] == "not_run: controller hybrid has no ood_wind episodes"
    )
    assert table.loc["H2", "status"] == "not_run: controller ppo was not evaluated"
    assert table.loc["H3:auc", "status"].startswith("not_run: independent seed groups")
    assert table.loc["H5", "status"] == "descriptive"
    assert table.loc["H4:terminal_miss.sd", "status"] == "ok"


def test_without_the_learned_controllers_every_hypothesis_is_not_run(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    populate(tmp_path, "nominal", SPLITS, controllers=("baseline", "mpc"))
    table = analysis_tables(plan, SETTINGS)["hypothesis_tests"]
    assert table["status"].str.startswith("not_run").all()
    assert table["p_value"].isna().all()
    assert table["holm_adjusted"].isna().all()
    assert analysis_tables(plan, SETTINGS)["learning_efficiency"].empty


def test_a_held_out_split_is_needed_for_the_degradation_hypothesis(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    splits = {"id_test": 8}
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping, splits=splits)
    populate(tmp_path, "nominal", splits, controllers=("mpc", "ppo", "hybrid"))
    table = analysis_tables(plan, SETTINGS)["hypothesis_tests"].set_index("test_id")
    assert (
        table.loc["H2", "status"] == "not_run: no held-out split was evaluated for both controllers"
    )
    assert "H2s" not in table.index


def test_spreads_need_at_least_two_episodes(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    splits = {"id_test": 1, "ood_wind": 1}
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping, splits=splits)
    populate(tmp_path, "nominal", splits)
    table = analysis_tables(plan, SETTINGS)["hypothesis_tests"].set_index("test_id")
    assert (
        table.loc["H4:terminal_miss.sd", "status"] == "not_run: a spread needs at least 2 episodes"
    )
    assert table.loc["H4:terminal_miss.iqr", "status"] == "ok"


def test_a_single_training_seed_cannot_support_the_two_group_tests(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    populate(tmp_path, "nominal", SPLITS, seeds=(0,))
    tables = analysis_tables(plan, SETTINGS)
    hypotheses = tables["hypothesis_tests"].set_index("test_id")
    assert hypotheses.loc["H2", "status"].startswith("not_run: independent seed groups")
    assert hypotheses.loc["H1:id_test", "status"] == "ok"
    comparisons = tables["comparisons"]
    notes = comparisons[comparisons["comparison"] == "hybrid_vs_ppo"]["note"].dropna()
    assert len(notes) == len(SPLITS)
    assert notes.str.contains("at least 2 training seeds").all()
    descriptive = tables["descriptive"]
    learned = descriptive[
        (descriptive["controller"] == "ppo") & (descriptive["metric"] == "success")
    ]
    assert learned["seed_sd"].isna().all()


def test_saturated_seed_groups_make_the_rank_test_undefined(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    perfect = {"success": 1.0, "violation": 0.0}
    populate(tmp_path, "nominal", SPLITS, quality={"hybrid": perfect, "ppo": perfect})
    table = analysis_tables(plan, SETTINGS)["hypothesis_tests"].set_index("test_id")
    assert table.loc["H2", "status"] == (
        "not_run: the rank test is undefined because all seed values are identical"
    )
    assert math.isnan(table.loc["H2", "p_value"])
    assert table.loc["H1:id_test", "status"] == "ok"


def test_estimands_change_the_primary_procedure(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    estimands = {"terminal_miss": "location", "terminal_speed": "median"}
    plan = main_plan(
        tiny_experiment_configs,
        tmp_path,
        experiment_mapping,
        analysis__estimands=estimands,
        splits={"id_test": 8},
    )
    populate(tmp_path, "nominal", {"id_test": 8}, controllers=("baseline", "mpc"))
    table = analysis_tables(plan, SETTINGS)["comparisons"]
    rows = table[(table["split"] == "id_test") & (table["role"] != "secondary")]
    location = rows[rows["metric"] == "terminal_miss"]
    assert list(location["procedure"]) == [
        "wilcoxon_signed_rank_pratt",
        "sign_test",
        "sign_flip_permutation_of_mean",
    ]
    assert list(location["role"]) == ["primary", "sensitivity", "sensitivity"]
    assert location["note"].iloc[0].startswith("rank_biserial=")
    median = rows[rows["metric"] == "terminal_speed"]
    assert list(median["procedure"]) == ["sign_test", "wilcoxon_signed_rank_pratt"]
    assert set(median["estimand"]) == {"median"}


def test_paired_rows_validate_the_estimand_choices_on_known_data() -> None:
    first = np.array([1.0, 2.0, 3.5, 4.0, 6.0])
    second = np.array([0.5, 2.5, 3.0, 3.0, 4.0])
    base = {
        "comparison": "a_vs_b",
        "level": "L2",
        "condition": "nominal",
        "split": "s",
        "metric": "m",
    }
    rows = paired_rows(first, second, "mean", SETTINGS, "label", base)
    primary = rows[0]
    assert primary["estimate"] == pytest.approx(np.mean(first - second))
    assert primary["n_pairs"] == 5
    assert rows[1]["estimate"] == pytest.approx(primary["estimate"])
    single = paired_rows(first[:1], second[:1], "mean", SETTINGS, "label", base)
    assert [row["procedure"] for row in single] == [
        "sign_flip_permutation_of_mean",
        "wilcoxon_signed_rank_pratt",
        "trimmed_mean_sign_flip_permutation",
    ]
    again = paired_rows(first, second, "mean", SETTINGS, "label", base)
    assert [row["p_value"] for row in again] == [row["p_value"] for row in rows]


def test_learning_tables_flag_incomplete_runs_and_censoring(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    populate(tmp_path, "nominal", SPLITS, curves=False)
    for seed in range(4):
        write_run(tmp_path, "nominal", "ppo", seed, [0.0, 0.2, 0.3], resumes=1 if seed == 0 else 0)
        write_run(tmp_path, "nominal", "hybrid", seed, [0.0, 0.5, 0.9])
    write_run(tmp_path, "nominal", "ppo", 3, [0.0, 0.2], status=STATUS_INTERRUPTED, episodes=7)
    tables = analysis_tables(plan, SETTINGS)
    efficiency = tables["learning_efficiency"]
    ppo = efficiency[efficiency["controller"] == "ppo"].set_index("training_seed")
    assert ppo.loc[3, "status"] == "interrupted"
    assert ppo.loc[0, "status"] == "completed"
    assert ppo["steps_to_threshold"].isna().all()
    assert not ppo["reached_threshold"].any()
    assert (efficiency[efficiency["controller"] == "hybrid"]["steps_to_threshold"] == 500).all()
    curves = tables["learning_curves"]
    assert set(curves[curves["controller"] == "ppo"]["n_training_seeds"]) == {3}
    assert set(curves[curves["controller"] == "hybrid"]["n_training_seeds"]) == {4}
    assert (curves["ci_low"] <= curves["mean"]).all()
    hypotheses = tables["hypothesis_tests"].set_index("test_id")
    steps = hypotheses.loc["H3:steps_to_threshold"]
    assert steps["status"] == "ok"
    assert "censored seeds: hybrid 0, ppo 3" in steps["note"]
    assert steps["estimate"] < 0.0
    compute = tables["compute"]
    flags = compute[(compute["kind"] == "training") & (compute["controller"] == "ppo")]
    assert flags.set_index("training_seed").loc[0, "wall_includes_resumes"]
    assert flags.set_index("training_seed").loc[3, "status"] == "interrupted"


def test_compute_table_reports_training_evaluation_step_cost_and_total(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    _, tables, _ = main
    compute = tables["compute"]
    assert set(compute["kind"]) == {"training", "evaluation", "step_cost", "total"}
    training = compute[compute["kind"] == "training"]
    assert len(training) == 8
    assert (training["steps"] == 1000).all()
    assert (training["cpu_hours"] == training["wall_seconds"] / 3600.0).all()
    evaluation = compute[compute["kind"] == "evaluation"]
    assert len(evaluation) == 5 + 5 + 40
    assert (evaluation["wall_seconds"] == 1.5).all()
    cost = compute[compute["kind"] == "step_cost"]
    assert (cost["step_time_mean_ms"] > 0).all()
    assert cost[cost["controller"] == "baseline"]["solve_time_mean_ms"].isna().all()
    assert cost[cost["controller"] == "mpc"]["solve_time_mean_ms"].notna().all()
    assert (cost["n_episodes"] == 8).all()
    total = compute[compute["kind"] == "total"].iloc[0]
    assert total["n_training_seeds"] == 8
    assert total["n_episodes"] == 50 * 8
    assert total["wall_seconds"] == pytest.approx(
        training["wall_seconds"].sum() + evaluation["wall_seconds"].sum()
    )


def test_environment_record_reads_the_manifest_or_falls_back_to_this_host(
    main: tuple[Plan, dict[str, pd.DataFrame], Path],
) -> None:
    plan, _, root = main
    fallback = environment_record(root)
    assert fallback["source"].startswith("analysis host")
    assert fallback["hardware"]["cpu_count"]
    assert fallback["packages"]["python"]
    write_experiment_manifest(plan)
    recorded = environment_record(root)
    assert recorded["source"] == "experiment_manifest.json"
    assert recorded["packages"]["python"] == fallback["packages"]["python"]
    assert "cpu_hours_basis" in recorded
    (root / "experiment_manifest.json").unlink()


def test_loaders_skip_incomplete_evaluations_unreadable_runs_and_other_folders(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    frame = synthetic_frame("mpc", None, "id_test", 3)
    write_evaluation(tmp_path, "nominal", frame)
    other = synthetic_frame("baseline", None, "id_test", 3)
    write_evaluation(tmp_path, "nominal", other)
    meta = tmp_path / EVALUATION_DIR / "nominal" / "baseline_id_test.meta.json"
    write_json(meta, {"status": "running"})
    frames, metas = load_frames(tmp_path)
    assert list(frames) == [("nominal", "mpc", None, "id_test")]
    assert list(metas) == list(frames)
    write_run(tmp_path, "nominal", "ppo", 0, [0.0, 1.0])
    broken = run_dir_for(tmp_path, "nominal", "hybrid", 1)
    broken.mkdir(parents=True)
    (broken / "manifest.json").write_text("{broken", encoding="utf-8")
    (tmp_path / RUNS_DIR / "nominal" / "scratch").mkdir()
    (run_dir_for(tmp_path, "nominal", "ppo", 5)).mkdir()
    runs = load_runs(tmp_path)
    assert [(run.controller, run.training_seed) for run in runs] == [("ppo", 0)]
    assert runs[0].curve is not None
    bare = run_dir_for(tmp_path, "nominal", "ppo", 9)
    write_run(tmp_path, "nominal", "ppo", 9, [0.0])
    (bare / "learning_curve.csv").unlink()
    assert {run.training_seed: run.curve is None for run in load_runs(tmp_path)} == {
        0: False,
        9: True,
    }
    assert load_results(plan.config, tmp_path, plan).conditions == ("nominal",)


def test_results_reject_policies_with_different_episode_sets(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    first = synthetic_frame("ppo", 0, "id_test", 4)
    second = synthetic_frame("ppo", 1, "id_test", 4)
    second["episode_seed"] = second["episode_seed"] + 1
    write_evaluation(tmp_path, "nominal", first)
    write_evaluation(tmp_path, "nominal", second)
    results: Results = load_results(plan.config, tmp_path, plan)
    with pytest.raises(ValueError, match="differ in episode sets"):
        results.matrix("nominal", "ppo", "id_test", "success")


def test_analysis_needs_completed_evaluations(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    with pytest.raises(ConfigError, match="no completed evaluation"):
        analysis_tables(plan, SETTINGS)


def test_analysis_settings_are_validated_and_streams_are_independent() -> None:
    for kwargs in ({"n_bootstrap": 0}, {"n_permutations": True}, {"seed": -1}, {"seed": 1.5}):
        with pytest.raises(ValueError, match="must be"):
            AnalysisSettings(**kwargs)
    settings = AnalysisSettings(10, 10, seed=5)
    first = settings.rng("a", 1).random()
    assert first == settings.rng("a", 1).random()
    assert first != settings.rng("a", 2).random()
    assert first != AnalysisSettings(10, 10, seed=6).rng("a", 1).random()
    assert settings.rng().random() == settings.rng().random()


def test_learned_seeds_use_the_declared_controller_set() -> None:
    assert LEARNED == ("ppo", "hybrid")


def test_metrics_without_any_valid_value_are_listed_with_their_exclusions(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    splits = {"id_test": 4}
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping, splits=splits)
    for controller in ("baseline", "mpc"):
        frame = synthetic_frame(controller, None, "id_test", 4)
        for column in ("touchdown_miss", "touchdown_speed", "touchdown_abs_theta", "touchdown_vx"):
            frame[column] = math.nan
        write_evaluation(tmp_path, "nominal", frame)
    tables = analysis_tables(plan, SETTINGS)
    descriptive = tables["descriptive"]
    row = descriptive[
        (descriptive["controller"] == "mpc") & (descriptive["metric"] == "touchdown_miss")
    ].iloc[0]
    assert row["n_valid"] == 0
    assert row["n_excluded"] == 4
    assert math.isnan(row["mean"])
    comparisons = tables["comparisons"]
    secondary = comparisons[comparisons["role"] == "secondary"]
    assert (secondary["n_pairs"] == 0).all()
    assert (secondary["n_excluded_pairs"] == 4).all()
    assert secondary["estimate"].isna().all()


def test_splits_missing_for_one_controller_are_skipped_in_comparisons(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    populate(tmp_path, "nominal", {"id_test": 8}, controllers=("mpc",))
    populate(tmp_path, "nominal", {"id_test": 8, "ood_wind": 8}, controllers=("ppo", "hybrid"))
    populate(tmp_path, "nominal", {"id_test": 8}, controllers=("baseline",))
    for seed in range(4):
        write_evaluation(tmp_path, "nominal", synthetic_frame("hybrid", seed, "ood_atmos", 8))
    tables = analysis_tables(plan, SETTINGS)
    comparisons = tables["comparisons"]
    learned = comparisons[comparisons["comparison"] == "hybrid_vs_mpc"]
    assert set(learned["split"]) == {"id_test"}
    assert set(comparisons[comparisons["comparison"] == "hybrid_vs_ppo"]["split"]) == {
        "id_test",
        "ood_wind",
    }
    assert set(tables["per_seed_tests"]["split"]) == {"id_test"}


def test_curves_are_aggregated_only_over_completed_runs(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = main_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    populate(tmp_path, "nominal", {"id_test": 4}, curves=False)
    write_run(tmp_path, "nominal", "ppo", 0, [0.0, 0.5], status=STATUS_INTERRUPTED)
    write_run(tmp_path, "nominal", "hybrid", 0, [0.0, 0.5], ended=False)
    tables = analysis_tables(plan, SETTINGS)
    assert tables["learning_curves"].empty
    assert set(tables["learning_efficiency"]["status"]) == {"interrupted", "running"}
    compute = tables["compute"]
    running = compute[(compute["kind"] == "training") & (compute["controller"] == "hybrid")]
    assert running["wall_seconds"].isna().all()
