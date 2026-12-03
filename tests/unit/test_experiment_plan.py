from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.evaluation.manifest import (
    STATUS_COMPLETED,
    STATUS_INTERRUPTED,
    finish,
    new_manifest,
    write_manifest,
)
from aero_rlmpc.experiments import experiment_config_from_config
from aero_rlmpc.experiments.runner import (
    build_plan,
    discover_runs,
    materialize,
    run_dir_for,
    select_jobs,
    validate_selection,
)
from aero_rlmpc.utils import ConfigError

Mapper = Callable[..., dict[str, Any]]


def plan_for(configs: Path, root: Path, document: dict[str, Any], source: Path | None = None):
    return build_plan(experiment_config_from_config(document), root, configs, source)


def test_main_plan_has_one_job_per_controller_and_training_seed(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = plan_for(tiny_experiment_configs, tmp_path, experiment_mapping())
    assert [item.name for item in plan.conditions] == ["nominal"]
    assert [(job.controller, job.seed) for job in plan.train_jobs] == [
        ("ppo", 0),
        ("ppo", 1),
        ("hybrid", 0),
        ("hybrid", 1),
    ]
    assert [(job.controller, job.training_seed) for job in plan.eval_jobs] == [
        ("baseline", None),
        ("mpc", None),
        ("ppo", 0),
        ("ppo", 1),
        ("hybrid", 0),
        ("hybrid", 1),
    ]
    first = plan.train_jobs[0]
    assert first.run_dir == tmp_path / "runs" / "nominal" / "ppo_seed0"
    assert first.run_dir == run_dir_for(tmp_path, "nominal", "ppo", 0)
    assert first.hybrid is None
    assert plan.train_jobs[2].hybrid is not None
    assert first.config_dir == tiny_experiment_configs
    assert first.ppo.total_timesteps == 64
    assert first.name == "nominal/ppo_seed0"
    assert plan.eval_jobs[2].name == "nominal/ppo_seed0"
    assert plan.eval_jobs[0].name == "nominal/baseline"
    assert plan.eval_jobs[0].splits == (("id_test", 2), ("calm_nominal", 2))
    assert plan.eval_jobs[0].output_dir == tmp_path / "evaluation" / "nominal"
    assert plan.source_root is None


@pytest.mark.parametrize(
    ("budget", "seeds", "steps"),
    [
        ("target", 2, 64),
        ("fallback_steps", 2, 32),
        ("fallback_seeds", 1, 64),
        ("fallback_both", 1, 32),
    ],
)
def test_the_budget_decision_sets_the_planned_seeds_and_steps(
    tiny_experiment_configs: Path,
    tmp_path: Path,
    experiment_mapping: Mapper,
    budget: str,
    seeds: int,
    steps: int,
) -> None:
    plan = plan_for(tiny_experiment_configs, tmp_path, experiment_mapping(budget=budget))
    assert len(plan.train_jobs) == 2 * seeds
    assert {job.total_timesteps for job in plan.train_jobs} == {steps}
    assert {job.ppo.total_timesteps for job in plan.train_jobs} == {steps}
    hybrids = [job.hybrid for job in plan.train_jobs if job.hybrid is not None]
    assert {item.ppo.total_timesteps for item in hybrids} == {steps}


def test_ablation_levels_equal_to_the_base_are_folded_into_nominal(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    document = experiment_mapping(
        kind="ablations",
        ablations={
            "rho_beta": [0.1, 0.3],
            "horizon": [5, 10],
            "actuator_lag": [0.0, 0.1],
            "residual_observation": ["full", "reduced"],
            "residual_init": ["zero", "default"],
            "clip_range": [0.2, 0.1],
            "norm_reward": [False, True],
        },
    )
    plan = plan_for(tiny_experiment_configs, tmp_path, document)
    names = [item.name for item in plan.conditions]
    assert names == [
        "nominal",
        "rho_beta=0.1",
        "horizon=10",
        "actuator_lag=0.1",
        "residual_observation=reduced",
        "residual_init=default",
        "clip_range=0.1",
        "norm_reward=true",
    ]
    by_name = {item.name: item for item in plan.conditions}
    assert by_name["rho_beta=0.1"].controllers == ("hybrid",)
    assert by_name["horizon=10"].controllers == ("mpc", "hybrid")
    assert by_name["actuator_lag=0.1"].controllers == ("baseline", "mpc", "ppo", "hybrid")
    assert by_name["clip_range=0.1"].controllers == ("ppo", "hybrid")
    assert plan.base["horizon"] == 5
    assert plan.base["rho_beta"] == 0.3


def test_ablation_conditions_configure_training_and_directories(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    document = experiment_mapping(
        kind="ablations",
        ablations={
            "rho_beta": [0.1],
            "horizon": [10],
            "residual_observation": ["reduced"],
            "residual_init": ["default"],
            "clip_range": [0.1],
        },
    )
    plan = plan_for(tiny_experiment_configs, tmp_path, document)
    jobs = {(job.condition, job.controller, job.seed): job for job in plan.train_jobs}
    rho = jobs[("rho_beta=0.1", "hybrid", 0)]
    assert rho.hybrid is not None
    assert rho.hybrid.residual.rho_beta == 0.1
    assert rho.config_dir == tiny_experiment_configs
    horizon = jobs[("horizon=10", "hybrid", 1)]
    assert horizon.config_dir == tmp_path / "configs" / "horizon=10"
    assert ("horizon=10", "ppo", 0) not in jobs
    reduced = jobs[("residual_observation=reduced", "hybrid", 0)]
    assert reduced.hybrid is not None
    assert not reduced.hybrid.residual.include_mpc_features
    default = jobs[("residual_init=default", "hybrid", 0)]
    assert default.hybrid is not None
    assert not default.hybrid.residual.zero_init
    clip = jobs[("clip_range=0.1", "ppo", 0)]
    assert clip.ppo.clip_range == 0.1
    assert clip.hybrid is None
    other = jobs[("clip_range=0.1", "hybrid", 0)]
    assert other.hybrid is not None
    assert other.hybrid.ppo.clip_range == 0.1
    assert jobs[("nominal", "ppo", 0)].ppo.clip_range == 0.2
    eval_jobs = {(job.condition, job.controller): job for job in plan.eval_jobs}
    assert eval_jobs[("horizon=10", "mpc")].controller_dir == tmp_path / "configs" / "horizon=10"
    assert eval_jobs[("horizon=10", "mpc")].env_dir == tmp_path / "configs" / "horizon=10"
    assert ("horizon=10", "baseline") not in eval_jobs


def test_materialize_writes_only_the_overlays_a_plan_needs(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    document = experiment_mapping(kind="ablations", ablations={"horizon": [10], "rho_beta": [0.1]})
    plan = plan_for(tiny_experiment_configs, tmp_path, document)
    assert not (tmp_path / "configs").exists()
    materialize(plan)
    assert sorted(path.name for path in (tmp_path / "configs").iterdir()) == ["horizon=10"]
    mpc = tmp_path / "configs" / "horizon=10" / "controllers" / "mpc.yaml"
    assert "horizon: 10" in mpc.read_text(encoding="utf-8")


def source_root(tmp_path: Path, seeds: dict[str, dict[int, str]]) -> Path:
    root = tmp_path / "source"
    for controller, runs in seeds.items():
        for seed, status in runs.items():
            run_dir = run_dir_for(root, "nominal", controller, seed)
            manifest = new_manifest(controller, seed, {"a": 1}, 64, "cpu")
            write_manifest(run_dir, finish(manifest, status, 64))
    return root


def test_sensitivity_plan_evaluates_the_completed_source_runs(
    tiny_experiment_configs: Path, tmp_path: Path
) -> None:
    source = source_root(
        tmp_path,
        {
            "ppo": {0: STATUS_COMPLETED, 1: STATUS_INTERRUPTED},
            "hybrid": {0: STATUS_COMPLETED, 1: STATUS_COMPLETED},
        },
    )
    (source / "runs" / "nominal" / "ppo_seed2").mkdir()
    (source / "runs" / "nominal" / "notes").mkdir()
    document = {
        "name": "sens",
        "kind": "sensitivity",
        "description": "sweeps",
        "source": "tiny",
        "controllers": ["baseline", "ppo", "hybrid"],
        "evaluation": {"splits": {"id_test": 2}},
        "analysis": {"success_threshold": 0.5},
        "sensitivity": {
            "thresholds": {"v_soft": [0.1], "d_pad": [0.05]},
            "max_thrust": [1.5, 2.0],
            "drag_scale": [1.0, 1.5],
            "density_scale": [0.8],
        },
    }
    plan = plan_for(tiny_experiment_configs, tmp_path / "out", document, source)
    assert plan.train_jobs == ()
    names = [item.name for item in plan.conditions]
    assert names == ["nominal", "max_thrust=1.5", "drag_scale=1.5", "density_scale=0.8"]
    nominal = [job for job in plan.eval_jobs if job.condition == "nominal"]
    assert [(job.controller, job.training_seed) for job in nominal] == [
        ("baseline", None),
        ("ppo", 0),
        ("hybrid", 0),
        ("hybrid", 1),
    ]
    thrust = next(job for job in plan.eval_jobs if job.condition == "max_thrust=1.5")
    assert thrust.controller_dir == tiny_experiment_configs
    assert thrust.env_dir == tmp_path / "out" / "configs" / "max_thrust=1.5.evaluation"
    assert thrust.run_dir is None
    learned = next(job for job in plan.eval_jobs if job.controller == "hybrid")
    assert learned.run_dir == run_dir_for(source, "nominal", "hybrid", 0)
    assert discover_runs(source, "ppo") == {0: run_dir_for(source, "nominal", "ppo", 0)}
    assert discover_runs(tmp_path / "nowhere", "ppo") == {}
    materialize(plan)
    assert (tmp_path / "out" / "configs" / "max_thrust=1.5.evaluation").is_dir()
    assert not (tmp_path / "out" / "configs" / "max_thrust=1.5").exists()


def test_a_source_root_belongs_to_sensitivity_experiments_only(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    with pytest.raises(ConfigError, match="source output root"):
        plan_for(tiny_experiment_configs, tmp_path, experiment_mapping(), tmp_path)
    sensitivity = {
        "name": "sens",
        "kind": "sensitivity",
        "description": "sweeps",
        "source": "tiny",
        "controllers": ["baseline"],
        "evaluation": {"splits": {"id_test": 2}},
        "analysis": {"success_threshold": 0.5},
        "sensitivity": {
            "thresholds": {"v_soft": [0.1], "d_pad": [0.05]},
            "max_thrust": [1.5],
        },
    }
    with pytest.raises(ConfigError, match="source output root"):
        plan_for(tiny_experiment_configs, tmp_path, sensitivity)


def test_plans_are_checked_against_the_split_pools(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    with pytest.raises(ConfigError, match="episode seeds"):
        plan_for(
            tiny_experiment_configs,
            tmp_path,
            experiment_mapping(evaluation__splits={"calm_nominal": 51}),
        )


def test_selection_is_validated_and_filters_jobs(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = plan_for(
        tiny_experiment_configs, tmp_path, experiment_mapping(controllers=["mpc", "ppo"])
    )
    validate_selection(plan, None, None)
    validate_selection(plan, ["ppo"], [0, 1])
    with pytest.raises(ConfigError, match="not part of"):
        validate_selection(plan, ["hybrid"], None)
    with pytest.raises(ConfigError, match="not planned"):
        validate_selection(plan, None, [7])
    assert [(job.controller, job.seed) for job in select_jobs(plan.train_jobs, ["ppo"], [1])] == [
        ("ppo", 1)
    ]
    chosen = select_jobs(plan.eval_jobs, ["mpc", "ppo"], [0])
    assert [(job.controller, job.training_seed) for job in chosen] == [("mpc", None), ("ppo", 0)]
    assert len(select_jobs(plan.eval_jobs, None, None)) == len(plan.eval_jobs)
    assert [job.controller for job in select_jobs(plan.eval_jobs, ["mpc"], None)] == ["mpc"]
