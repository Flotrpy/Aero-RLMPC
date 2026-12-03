from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.experiments import (
    BUDGETS,
    AnalysisPlan,
    EvaluationPlan,
    ExperimentConfig,
    Fallback,
    NonInferiority,
    SeedRange,
    SensitivityPlan,
    TrainingPlan,
    check_against_splits,
    experiment_config_from_config,
    load_experiment_config,
)
from aero_rlmpc.utils import ConfigError, load_seed_splits

MAIN: dict[str, Any] = {
    "name": "demo",
    "kind": "main",
    "description": "demo experiment",
    "budget": "target",
    "controllers": ["baseline", "mpc", "ppo", "hybrid"],
    "training": {
        "seeds": {"start": 0, "count": 10},
        "total_timesteps": 1_000_000,
        "ppo_config": "controllers/ppo.yaml",
        "hybrid_config": "controllers/hybrid.yaml",
        "fallback": {"seeds": 5, "total_timesteps": 500_000},
    },
    "evaluation": {"checkpoint": "final", "splits": {"id_test": 200, "calm_nominal": 50}},
    "analysis": {"success_threshold": 0.8, "estimands": {}, "non_inferiority": None},
}
SENSITIVITY: dict[str, Any] = {
    "name": "sens",
    "kind": "sensitivity",
    "description": "sweeps",
    "source": "main",
    "controllers": ["baseline", "mpc"],
    "evaluation": {"splits": {"id_test": 200}},
    "analysis": {"success_threshold": 0.8},
    "sensitivity": {
        "thresholds": {"v_soft": [0.05, 0.1], "d_pad": [0.025, 0.05]},
        "max_thrust": [1.5, 2.5],
    },
}


def variant(base: dict[str, Any], **changes: Any) -> dict[str, Any]:
    document = copy.deepcopy(base)
    for dotted, value in changes.items():
        keys = dotted.split("__")
        node = document
        for key in keys[:-1]:
            node = node[key]
        if value is DROP:
            del node[keys[-1]]
        else:
            node[keys[-1]] = value
    return document


DROP = object()


def test_shipped_configs_load_and_match_the_split_pools(repo_root: Path) -> None:
    pools = load_seed_splits(repo_root / "configs" / "env" / "splits.yaml")
    names = ("main", "pilot", "ablations", "sensitivity")
    configs = {
        name: load_experiment_config(repo_root / "configs" / "experiments" / f"{name}.yaml")
        for name in names
    }
    for config in configs.values():
        check_against_splits(config, pools)
    main = configs["main"]
    assert main.seeds == tuple(range(10))
    assert main.total_timesteps == 1_000_000
    assert main.budget == "target"
    assert dict(main.evaluation.splits) == {
        "id_test": 200,
        "ood_wind": 200,
        "ood_atmos": 200,
        "ood_combined": 200,
        "calm_nominal": 50,
    }
    pilot = configs["pilot"]
    assert pilot.seeds == (0, 1, 2)
    assert pilot.total_timesteps == 100_000
    assert tuple(pilot.evaluation.splits) == ("validation",)
    assert configs["ablations"].budget == "fallback_both"
    assert configs["ablations"].seeds == (0, 1, 2, 3, 4)
    assert configs["ablations"].total_timesteps == 500_000
    assert configs["sensitivity"].sensitivity is not None
    assert configs["sensitivity"].sensitivity.source == "main"
    assert configs["sensitivity"].seeds == ()
    assert configs["sensitivity"].total_timesteps is None
    assert main.analysis.non_inferiority is None


def test_budgets_resolve_to_the_specified_targets_and_fallbacks() -> None:
    config = experiment_config_from_config(MAIN)
    assert config.training is not None
    expected = {
        "target": (10, 1_000_000),
        "fallback_steps": (10, 500_000),
        "fallback_seeds": (5, 1_000_000),
        "fallback_both": (5, 500_000),
    }
    assert set(expected) == set(BUDGETS)
    for budget, (seeds, steps) in expected.items():
        resolved_seeds, resolved_steps = config.training.resolve(budget)
        assert (len(resolved_seeds), resolved_steps) == (seeds, steps)
        chosen = experiment_config_from_config(variant(MAIN, budget=budget))
        assert (len(chosen.seeds), chosen.total_timesteps) == (seeds, steps)
    assert config.training.resolve("fallback_both")[0] == (0, 1, 2, 3, 4)


def test_the_budget_has_no_default() -> None:
    with pytest.raises(ConfigError, match="budget"):
        experiment_config_from_config(variant(MAIN, budget=DROP))
    with pytest.raises(ConfigError, match="budget"):
        experiment_config_from_config(variant(MAIN, training=DROP))
    with pytest.raises(ConfigError, match="budget"):
        experiment_config_from_config(variant(MAIN, budget="maximum"))


def test_a_fallback_budget_needs_a_fallback_section() -> None:
    bare = variant(MAIN, training__fallback=DROP)
    assert experiment_config_from_config(bare).training is not None
    for budget in ("fallback_steps", "fallback_seeds", "fallback_both"):
        with pytest.raises(ConfigError, match="fallback"):
            experiment_config_from_config(variant(bare, budget=budget))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"training__fallback__seeds": 11}, "exceed"),
        ({"training__fallback__total_timesteps": 2_000_000}, "exceed"),
        ({"training__fallback__seeds": 0}, "positive"),
        ({"training__seeds__count": 0}, "positive"),
        ({"training__seeds__start": -1}, "non-negative"),
        ({"training__seeds__start": True}, "integer"),
        ({"training__total_timesteps": 0}, "positive"),
        ({"training__total_timesteps": 1.5}, "integer"),
        ({"training__ppo_config": ""}, "non-empty"),
        ({"training__hybrid_config": 3}, "string"),
        ({"training__extra": 1}, "unknown keys"),
        ({"training__seeds": [0, 1]}, "mapping"),
        ({"training__fallback": 5}, "mapping"),
        ({"training": []}, "mapping"),
    ],
)
def test_training_section_is_validated(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        experiment_config_from_config(variant(MAIN, **changes))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"name": "bad name"}, "name"),
        ({"name": ""}, "name"),
        ({"name": 5}, "string"),
        ({"kind": "final"}, "kind"),
        ({"description": "  "}, "description"),
        ({"controllers": []}, "controllers"),
        ({"controllers": ["baseline", "baseline"]}, "repeat"),
        ({"controllers": ["lqr"]}, "controllers"),
        ({"controllers": "ppo"}, "controllers"),
        ({"unknown": 1}, "unknown keys"),
        ({"evaluation__splits": {}}, "empty"),
        ({"evaluation__splits": {"id_test": 0}}, "positive"),
        ({"evaluation__splits": {"id_test": True}}, "integer"),
        ({"evaluation__splits": {"train": 5}}, "may evaluate only"),
        ({"evaluation__splits": {"validation": 5}}, "may evaluate only"),
        ({"evaluation__checkpoint": "best"}, "checkpoint"),
        ({"evaluation__splits": [1]}, "mapping"),
        ({"evaluation__bogus": 1}, "unknown keys"),
        ({"analysis__success_threshold": 0}, "success_threshold"),
        ({"analysis__success_threshold": 1.5}, "success_threshold"),
        ({"analysis__success_threshold": "high"}, "number"),
        ({"analysis__estimands": {"success": "mean"}}, "unknown metric"),
        ({"analysis__estimands": {"terminal_miss": "mode"}}, "estimand"),
        ({"analysis__estimands": []}, "mapping"),
        ({"analysis__non_inferiority": {"margin": 0.03}}, "missing keys"),
        ({"analysis__non_inferiority": {"margin": 0.0, "justification": "x"}}, "margin"),
        ({"analysis__non_inferiority": {"margin": 0.03, "justification": " "}}, "justification"),
        ({"analysis__non_inferiority": 0.03}, "mapping"),
        ({"source": "main"}, "source"),
        ({"sensitivity": {}}, "sensitivity"),
        ({"ablations": {"rho_beta": [0.1]}}, "main experiment"),
    ],
)
def test_main_configuration_is_validated(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        experiment_config_from_config(variant(MAIN, **changes))


def test_missing_sections_are_reported() -> None:
    for key in ("name", "kind", "description", "controllers", "evaluation", "analysis"):
        with pytest.raises(ConfigError, match="missing keys"):
            experiment_config_from_config(variant(MAIN, **{key: DROP}))
    with pytest.raises(ConfigError, match="mapping"):
        experiment_config_from_config([])  # type: ignore[arg-type]


def test_non_inferiority_needs_a_margin_and_a_justification_on_the_main_experiment() -> None:
    justified = variant(
        MAIN,
        analysis__non_inferiority={
            "margin": 0.04,
            "justification": "power calculation from the pilot",
        },
    )
    config = experiment_config_from_config(justified)
    assert config.analysis.non_inferiority == NonInferiority(
        0.04, "power calculation from the pilot"
    )
    pilot = variant(justified, kind="pilot", budget="target", evaluation__splits={"validation": 10})
    with pytest.raises(ConfigError, match="main experiment"):
        experiment_config_from_config(pilot)


def test_estimands_default_to_the_mean() -> None:
    config = experiment_config_from_config(
        variant(MAIN, analysis__estimands={"terminal_miss": "location", "control_effort": "median"})
    )
    assert config.analysis.estimand("terminal_miss") == "location"
    assert config.analysis.estimand("control_effort") == "median"
    assert config.analysis.estimand("terminal_speed") == "mean"


PILOT = variant(
    MAIN,
    kind="pilot",
    name="pilot",
    evaluation={"splits": {"validation": 50}},
    training__seeds={"start": 0, "count": 3},
    training__total_timesteps=100_000,
    training__fallback=DROP,
    ablations={"rho_beta": [0.05, 0.2], "clip_range": [0.1, 0.2], "norm_reward": [False, True]},
)


def test_the_pilot_targets_validation_seeds_only() -> None:
    config = experiment_config_from_config(PILOT)
    assert tuple(config.evaluation.splits) == ("validation",)
    assert config.seeds == (0, 1, 2)
    for split in ("id_test", "ood_wind", "calm_nominal", "train"):
        with pytest.raises(ConfigError, match="may evaluate only"):
            experiment_config_from_config(variant(PILOT, evaluation__splits={split: 5}))
    with pytest.raises(ConfigError, match="may evaluate only"):
        experiment_config_from_config(
            variant(PILOT, evaluation__splits={"validation": 5, "id_test": 5})
        )


def test_tests_splits_exclude_validation_for_every_other_kind() -> None:
    for kind in ("main", "ablations"):
        document = (
            variant(MAIN, kind=kind, ablations={"rho_beta": [0.1]} if kind == "ablations" else DROP)
            if kind == "ablations"
            else MAIN
        )
        with pytest.raises(ConfigError, match="may evaluate only"):
            experiment_config_from_config(variant(document, evaluation__splits={"validation": 10}))


ABLATION = variant(MAIN, kind="ablations", ablations={"horizon": [10, 30]})


@pytest.mark.parametrize(
    ("name", "levels"),
    [
        ("rho_beta", [0.05, 0.5]),
        ("residual_observation", ["full", "reduced"]),
        ("residual_init", ["zero", "default"]),
        ("horizon", [10, 30]),
        ("actuator_lag", [0.0, 0.1]),
        ("learning_rate", [1.0e-4]),
        ("clip_range", [0.1, 0.3]),
        ("ent_coef", [0.0, 0.01]),
        ("norm_reward", [False, True]),
    ],
)
def test_valid_ablation_grids(name: str, levels: list[Any]) -> None:
    config = experiment_config_from_config(variant(ABLATION, ablations={name: levels}))
    assert config.ablations[name] == tuple(levels)


@pytest.mark.parametrize(
    ("name", "levels", "match"),
    [
        ("rho_beta", [0.0], "rho_beta"),
        ("rho_beta", [1.5], "rho_beta"),
        ("rho_beta", [True], "rho_beta"),
        ("residual_observation", ["none"], "residual_observation"),
        ("residual_init", ["random"], "residual_init"),
        ("horizon", [0], "horizon"),
        ("horizon", [2.5], "horizon"),
        ("horizon", [True], "horizon"),
        ("horizon", [10, 10], "repeat"),
        ("norm_reward", [1], "norm_reward"),
        ("clip_range", [0.0], "clip_range"),
        ("learning_rate", [-1.0], "learning_rate"),
        ("actuator_lag", [-0.1], "actuator_lag"),
        ("ent_coef", [-0.1], "ent_coef"),
        ("horizon", [], "non-empty"),
        ("horizon", 10, "non-empty"),
        ("lag", [0.1], "unknown ablation"),
    ],
)
def test_malformed_ablation_grids(name: str, levels: Any, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        experiment_config_from_config(variant(ABLATION, ablations={name: levels}))


def test_ablations_need_a_grid_and_an_applicable_controller() -> None:
    with pytest.raises(ConfigError, match="at least one ablation grid"):
        experiment_config_from_config(variant(ABLATION, ablations={}))
    with pytest.raises(ConfigError, match="none selected"):
        experiment_config_from_config(
            variant(ABLATION, controllers=["baseline", "mpc"], ablations={"rho_beta": [0.1]})
        )
    with pytest.raises(ConfigError, match="mapping"):
        experiment_config_from_config(variant(ABLATION, ablations=[1]))


def test_sensitivity_configuration() -> None:
    config = experiment_config_from_config(SENSITIVITY)
    plan = config.sensitivity
    assert plan is not None
    assert (plan.source, plan.v_soft, plan.d_pad) == ("main", (0.05, 0.1), (0.025, 0.05))
    assert plan.max_thrust == (1.5, 2.5)
    assert plan.drag_scale == plan.density_scale == ()
    assert config.budget is None
    assert config.training is None


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"source": DROP}, "source"),
        ({"sensitivity": DROP}, "sensitivity"),
        ({"source": "bad name"}, "source"),
        ({"evaluation__splits": {"ood_wind": 10}}, "id_test"),
        ({"evaluation__splits": {"id_test": 5, "ood_wind": 5}}, "id_test"),
        ({"budget": "target"}, "no budget"),
        ({"sensitivity__thresholds__v_soft": []}, "non-empty"),
        ({"sensitivity__thresholds__d_pad": [0.05, "x"]}, "number"),
        ({"sensitivity__thresholds": {"v_soft": [0.1]}}, "missing keys"),
        ({"sensitivity__max_thrust": [0.0]}, "positive"),
        ({"sensitivity__max_thrust": DROP}, "sweep"),
        ({"sensitivity__unknown": [1.0]}, "unknown keys"),
        ({"ablations": {"horizon": [10]}}, "ablations"),
    ],
)
def test_sensitivity_configuration_is_validated(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        experiment_config_from_config(variant(SENSITIVITY, **changes))


def test_sensitivity_training_section_is_rejected() -> None:
    with pytest.raises(ConfigError, match="no budget"):
        experiment_config_from_config(variant(SENSITIVITY, training=MAIN["training"]))


def test_direct_construction_checks_types() -> None:
    with pytest.raises(TypeError, match="SeedRange"):
        TrainingPlan((0, 1), 10, "a", "b")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ablations"):
        ExperimentConfig(
            "x",
            "main",
            "d",
            ("mpc",),
            EvaluationPlan({"id_test": 1}),
            AnalysisPlan(),
            "target",
            TrainingPlan(SeedRange(0, 1), 10, "a", "b"),
            ablations={"horizon": (10,)},
        )
    with pytest.raises(ValueError, match="split names"):
        EvaluationPlan({3: 1})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="kind"):
        ExperimentConfig("x", "oops", "d", ("mpc",), EvaluationPlan({"id_test": 1}), AnalysisPlan())
    with pytest.raises(ValueError, match="positive integer"):
        Fallback(1, 0)
    evaluation, analysis = EvaluationPlan({"id_test": 1}), AnalysisPlan()
    training = TrainingPlan(SeedRange(0, 1), 10, "a", "b")
    with pytest.raises(ValueError, match="name must match"):
        ExperimentConfig(
            "bad name", "main", "d", ("mpc",), evaluation, analysis, "target", training
        )
    with pytest.raises(ValueError, match="non-empty subset"):
        ExperimentConfig("x", "main", "d", ("lqr",), evaluation, analysis, "target", training)
    with pytest.raises(ValueError, match="required by"):
        ExperimentConfig("x", "sensitivity", "d", ("mpc",), evaluation, analysis)
    with pytest.raises(ValueError, match="required by"):
        ExperimentConfig(
            "x",
            "main",
            "d",
            ("mpc",),
            evaluation,
            analysis,
            "target",
            training,
            sensitivity=SensitivityPlan("main", (0.1,), (0.1,), max_thrust=(1.5,)),
        )
    with pytest.raises(ValueError, match="budget must be one of"):
        ExperimentConfig("x", "main", "d", ("mpc",), evaluation, analysis, "huge", training)
    with pytest.raises(ValueError, match="must not be empty"):
        ExperimentConfig(
            "x",
            "ablations",
            "d",
            ("mpc",),
            evaluation,
            analysis,
            "target",
            training,
            ablations={"horizon": ()},
        )
    assert SeedRange(2, 3).seeds == (2, 3, 4)
    with pytest.raises(ValueError, match="positive integer"):
        SeedRange(0, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        SensitivityPlan("main", (), (0.1,), max_thrust=(1.5,))


def test_configurations_round_trip_through_their_mapping() -> None:
    justified = variant(
        MAIN,
        analysis__non_inferiority={"margin": 0.04, "justification": "documented"},
        analysis__estimands={"terminal_miss": "median"},
    )
    for document in (MAIN, justified, PILOT, ABLATION, SENSITIVITY):
        config = experiment_config_from_config(document)
        rebuilt = experiment_config_from_config(config.to_mapping())
        assert rebuilt == config
        assert rebuilt.hash == config.hash
    assert experiment_config_from_config(MAIN).hash != experiment_config_from_config(ABLATION).hash


def test_check_against_splits() -> None:
    config = experiment_config_from_config(MAIN)
    pools = {"id_test": range(100000, 100200), "calm_nominal": range(500000, 500050)}
    check_against_splits(config, pools)
    with pytest.raises(ConfigError, match="not defined"):
        check_against_splits(config, {"id_test": pools["id_test"]})
    with pytest.raises(ConfigError, match="50 episode seeds, 51 requested"):
        check_against_splits(
            experiment_config_from_config(variant(MAIN, evaluation__splits={"calm_nominal": 51})),
            pools,
        )


def test_load_experiment_config_reports_bad_files(
    tmp_yaml: Callable[..., Path], repo_root: Path
) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_experiment_config(repo_root / "configs" / "experiments" / "missing.yaml")
    with pytest.raises(ConfigError, match="'experiment'"):
        load_experiment_config(tmp_yaml("other: 1\n"))
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment_config(tmp_yaml("experiment: {name: x}\n"))
