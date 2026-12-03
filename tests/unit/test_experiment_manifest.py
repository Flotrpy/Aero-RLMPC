from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.evaluation.manifest import read_manifest, update_manifest
from aero_rlmpc.experiments import experiment_config_from_config
from aero_rlmpc.experiments.runner import (
    EXPERIMENT_MANIFEST,
    JOB_COMPLETED,
    JOB_SKIPPED,
    Plan,
    build_experiment_manifest,
    build_plan,
    describe_plan,
    estimate_runtime,
    experiment_state,
    load_throughput,
    run_experiment,
    write_experiment_manifest,
)
from aero_rlmpc.training.throughput import estimate_hours
from aero_rlmpc.utils import ConfigError

Mapper = Callable[..., dict[str, Any]]


def tiny_plan(configs: Path, root: Path, experiment_mapping: Mapper, **changes: Any) -> Plan:
    document = experiment_mapping(training__seeds={"start": 0, "count": 1}, **changes)
    return build_plan(experiment_config_from_config(document), root, configs)


@pytest.fixture(scope="module")
def finished(
    tiny_experiment_configs: Path,
    tmp_path_factory: pytest.TempPathFactory,
    experiment_mapping: Mapper,
) -> tuple[Plan, Path]:
    root = tmp_path_factory.mktemp("finished") / "out"
    plan = tiny_plan(
        tiny_experiment_configs, root, experiment_mapping, evaluation__splits={"calm_nominal": 2}
    )
    report = run_experiment(plan, "all", summary_dir=root.parent / "summary")
    assert not report.failed
    assert (root.parent / "summary" / "report.md").is_file()
    return plan, root


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_all_stages_train_evaluate_and_record_the_manifest(finished: tuple[Plan, Path]) -> None:
    plan, root = finished
    manifest = load(root / EXPERIMENT_MANIFEST)
    assert manifest["experiment"]["name"] == "tiny"
    assert manifest["experiment"]["config_hash"] == plan.config.hash
    assert manifest["budget"]["decision"] == "target"
    assert manifest["budget"]["planned_training_seeds"] == [0]
    assert manifest["budget"]["planned_total_timesteps"] == 64
    assert manifest["plan"]["conditions"] == ["nominal"]
    assert manifest["plan"]["n_train_jobs"] == 2
    assert manifest["plan"]["n_evaluation_jobs"] == 4
    training = manifest["training"]
    assert training["incomplete_runs"] == []
    assert training["seeds_completed"] == {"nominal/hybrid": [0], "nominal/ppo": [0]}
    for run in training["runs"]:
        assert run["status"] == "completed"
        assert run["steps_completed"] == 64
        assert run["planned_total_timesteps"] == 64
        assert run["device"] == "cpu"
    assert manifest["evaluation"]["missing"] == []
    assert len(manifest["evaluation"]["completed"]) == 4
    assert [item["stage"] for item in manifest["stages"]] == ["train", "evaluate", "analyze"]
    assert manifest["stages"][2]["summaries"]
    assert manifest["stages"][0]["outcomes"] == {
        "completed": 2,
        "skipped": 0,
        "failed": 0,
        "missing_run": 0,
    }
    assert manifest["provenance"]["packages"]["python"]
    assert manifest["provenance"]["cpu"]["cpu_count"]
    assert "git_commit" in manifest["provenance"]
    stamps = manifest["timestamps"]
    assert stamps["timezone"] == "America/New_York"
    assert stamps["created_utc"] <= stamps["updated_utc"]
    assert stamps["created_local"].endswith(("-05:00", "-04:00"))
    assert manifest["source"] is None


def test_rerunning_skips_completed_work_and_keeps_the_creation_time(
    finished: tuple[Plan, Path],
) -> None:
    plan, root = finished
    created = load(root / EXPERIMENT_MANIFEST)["timestamps"]["created_utc"]
    before = {job.run_dir: read_manifest(job.run_dir) for job in plan.train_jobs}
    seen: list[Any] = []
    summary = root.parent / "summary_again"
    report = run_experiment(plan, "all", on_done=seen.append, summary_dir=summary)
    assert {item.status for item in report.outcomes} == {JOB_SKIPPED}
    assert len(seen) == len(report.outcomes) == 6
    assert report.stages == ("train", "evaluate", "analyze")
    assert (summary / "report.md").is_file()
    assert "report" in report.summaries
    manifest = load(root / EXPERIMENT_MANIFEST)
    assert manifest["timestamps"]["created_utc"] == created
    assert [item["stage"] for item in manifest["stages"]][-3:] == ["train", "evaluate", "analyze"]
    assert manifest["stages"][-2]["outcomes"]["skipped"] == 4
    for job in plan.train_jobs:
        assert read_manifest(job.run_dir) == before[job.run_dir]


def test_filters_restrict_the_jobs_but_not_the_recorded_plan(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    report = run_experiment(plan, "train", controllers=["ppo"], seeds=[0])
    assert [item.name for item in report.outcomes] == ["nominal/ppo_seed0"]
    manifest = load(tmp_path / EXPERIMENT_MANIFEST)
    assert manifest["plan"]["n_train_jobs"] == 2
    assert manifest["stages"][0]["controllers"] == ["ppo"]
    assert manifest["stages"][0]["seeds"] == [0]
    assert manifest["training"]["seeds_completed"] == {"nominal/ppo": [0]}
    incomplete = manifest["training"]["incomplete_runs"]
    assert [(item["controller"], item["status"]) for item in incomplete] == [
        ("hybrid", "not_started")
    ]
    assert incomplete[0]["steps_completed"] == 0
    assert len(manifest["evaluation"]["missing"]) == 8


def test_actual_progress_of_an_interrupted_run_is_recorded_not_extrapolated(
    finished: tuple[Plan, Path],
) -> None:
    plan, _ = finished
    job = plan.train_jobs[0]
    original = read_manifest(job.run_dir)
    try:
        update_manifest(job.run_dir, status="interrupted", steps_completed=32)
        state = experiment_state(plan)
        assert state["training"]["incomplete_runs"][0]["steps_completed"] == 32
        assert state["training"]["incomplete_runs"][0]["status"] == "interrupted"
        assert state["training"]["seeds_completed"] == {"nominal/hybrid": [0]}
    finally:
        update_manifest(
            job.run_dir, status=original.status, steps_completed=original.steps_completed
        )


def test_an_unreadable_run_manifest_is_reported(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    broken = plan.train_jobs[0].run_dir
    broken.mkdir(parents=True)
    (broken / "manifest.json").write_text("{broken", encoding="utf-8")
    state = experiment_state(plan)
    assert state["training"]["incomplete_runs"][0]["status"] == "unreadable_manifest"


def test_interruption_still_writes_the_manifest(
    tiny_experiment_configs: Path,
    tmp_path: Path,
    experiment_mapping: Mapper,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)

    def stop(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("aero_rlmpc.experiments.runner.execute", stop)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(plan, "all", summary_dir=tmp_path / "summary")
    manifest = load(tmp_path / EXPERIMENT_MANIFEST)
    assert manifest["stages"] == []
    assert len(manifest["training"]["incomplete_runs"]) == 2


def test_run_experiment_validates_its_arguments(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    with pytest.raises(ValueError, match="stage must be"):
        run_experiment(plan, "report")
    with pytest.raises(ValueError, match="summary_dir is required"):
        run_experiment(plan, "analyze")
    with pytest.raises(ConfigError, match="not part of"):
        run_experiment(plan, "train", controllers=["lqr"])  # type: ignore[list-item]
    assert not (tmp_path / EXPERIMENT_MANIFEST).exists()


def test_sensitivity_manifest_records_its_source(
    tiny_experiment_configs: Path, tmp_path: Path, finished: tuple[Plan, Path]
) -> None:
    _, source = finished
    document = {
        "name": "sens",
        "kind": "sensitivity",
        "description": "sweeps",
        "source": "tiny",
        "controllers": ["baseline", "ppo"],
        "evaluation": {"splits": {"id_test": 2}},
        "analysis": {"success_threshold": 0.5},
        "sensitivity": {
            "thresholds": {"v_soft": [0.1], "d_pad": [0.05]},
            "max_thrust": [1.5],
        },
    }
    plan = build_plan(
        experiment_config_from_config(document), tmp_path / "out", tiny_experiment_configs, source
    )
    manifest = build_experiment_manifest(plan)
    assert manifest["source"]["name"] == "tiny"
    assert manifest["source"]["budget"]["decision"] == "target"
    assert manifest["source"]["runs_found"] == {"ppo": [0], "hybrid": [0]}
    assert manifest["budget"]["decision"] is None
    assert manifest["training"]["runs"] == []
    lonely = build_plan(
        experiment_config_from_config(document),
        tmp_path / "out2",
        tiny_experiment_configs,
        tmp_path,
    )
    assert build_experiment_manifest(lonely)["source"]["budget"] is None
    report = run_experiment(plan, "evaluate")
    assert not report.failed
    assert {item.status for item in report.outcomes} == {JOB_COMPLETED}
    assert len(report.outcomes) == 4
    assert write_experiment_manifest(plan) == tmp_path / "out" / EXPERIMENT_MANIFEST


THROUGHPUT = {
    "date": "2026-01-01",
    "c1": {"env_steps_per_second": 1000.0, "steps": 1000, "episodes": 5},
    "c2": {"env_steps_per_second": 100.0, "steps": 1000, "episodes": 10},
    "c3": {"env_steps_per_second": 500.0},
    "c4": {"env_steps_per_second": 100.0},
    "platform": {"cpu": {"platform": "test machine"}},
}


def test_runtime_estimate_follows_the_specified_formula(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(
        tiny_experiment_configs, tmp_path, experiment_mapping, training__total_timesteps=1_000_000
    )
    one = estimate_runtime(plan.train_jobs, plan.eval_jobs, THROUGHPUT, 1)
    expected_training = estimate_hours(1_000_000, 1, 500.0) + estimate_hours(1_000_000, 1, 100.0)
    assert one.training_hours == pytest.approx(expected_training)
    episodes = 4
    expected_evaluation = (
        estimate_hours(episodes * 200, 1, 1000.0)
        + estimate_hours(episodes * 100, 1, 100.0)
        + estimate_hours(episodes * 200, 1, 1000.0)
        + estimate_hours(episodes * 100, 1, 100.0)
    )
    assert one.evaluation_hours == pytest.approx(expected_evaluation)
    assert one.total_hours == pytest.approx(one.training_hours + one.evaluation_hours)
    two = estimate_runtime(plan.train_jobs, plan.eval_jobs, THROUGHPUT, 2)
    assert two.training_hours == pytest.approx(one.training_hours / 2)
    capped = estimate_runtime(plan.train_jobs, plan.eval_jobs, THROUGHPUT, 64)
    assert capped.training_hours == pytest.approx(one.training_hours / 4)
    assert estimate_runtime([], [], THROUGHPUT, 3).total_hours == 0.0


def test_estimates_need_the_episode_length_of_the_benchmark(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    broken = {**THROUGHPUT, "c1": {"env_steps_per_second": 1000.0}}
    with pytest.raises(ConfigError, match="steps and episodes"):
        estimate_runtime(plan.train_jobs, plan.eval_jobs, broken, 1)
    zero = {**THROUGHPUT, "c1": {"env_steps_per_second": 1000.0, "steps": 5, "episodes": 0}}
    with pytest.raises(ConfigError, match="steps and episodes"):
        estimate_runtime(plan.train_jobs, plan.eval_jobs, zero, 1)


def test_describe_plan_reports_jobs_and_labels_the_estimate(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    estimates = [estimate_runtime(plan.train_jobs, plan.eval_jobs, THROUGHPUT, n) for n in (1, 2)]
    lines = describe_plan(plan, plan.train_jobs, plan.eval_jobs, estimates, "tp.json", THROUGHPUT)
    text = "\n".join(lines)
    assert "experiment tiny (kind main)" in text
    assert f"configuration hash {plan.config.hash}" in text
    assert "budget decision target: 1 training seed(s) x 64 steps" in text
    assert "conditions (1): nominal" in text
    assert "training jobs: 2 (ppo 1, hybrid 1)" in text
    assert "evaluation jobs: 4, 16 paired episodes in total" in text
    assert "evaluation splits: id_test x 2, calm_nominal x 2" in text
    assert "estimate with 1 worker(s)" in text
    assert "estimate with 2 worker(s)" in text
    assert "benchmark date 2026-01-01, test machine" in text
    assert "none of this is a measured result" in text
    bare = describe_plan(plan, [], [], [], "tp.json", {})
    assert any("unknown machine" in line for line in bare)


def test_describe_plan_of_a_sensitivity_experiment_has_no_budget_line(
    tiny_experiment_configs: Path, tmp_path: Path
) -> None:
    document = {
        "name": "sens",
        "kind": "sensitivity",
        "description": "sweeps",
        "source": "tiny",
        "controllers": ["baseline"],
        "evaluation": {"splits": {"id_test": 2}},
        "analysis": {"success_threshold": 0.5},
        "sensitivity": {"thresholds": {"v_soft": [0.1], "d_pad": [0.05]}, "max_thrust": [1.5]},
    }
    plan = build_plan(
        experiment_config_from_config(document), tmp_path, tiny_experiment_configs, tmp_path
    )
    lines = describe_plan(plan, [], plan.eval_jobs, [], "tp.json", THROUGHPUT)
    assert not any(line.startswith("budget decision") for line in lines)


def test_load_throughput_validates_the_benchmark_file(tmp_path: Path, repo_root: Path) -> None:
    real = load_throughput(repo_root / "results" / "benchmarks" / "throughput.json")
    assert real["c4"]["env_steps_per_second"] > 0
    path = tmp_path / "throughput.json"
    path.write_text(json.dumps(THROUGHPUT), encoding="utf-8")
    assert load_throughput(path)["date"] == "2026-01-01"
    with pytest.raises(ConfigError, match="not found"):
        load_throughput(tmp_path / "missing.json")
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid JSON"):
        load_throughput(path)
    for broken in (
        {},
        {**THROUGHPUT, "c3": 5},
        {**THROUGHPUT, "c4": {"env_steps_per_second": "x"}},
    ):
        path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ConfigError, match="env_steps_per_second"):
            load_throughput(path)
    path.write_text("[1]", encoding="utf-8")
    with pytest.raises(ConfigError, match="c1"):
        load_throughput(path)
