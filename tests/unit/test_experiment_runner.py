from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from stable_baselines3 import PPO

from aero_rlmpc.controllers import BaselineController, Controller, MPCController
from aero_rlmpc.controllers.hybrid import HybridController
from aero_rlmpc.controllers.ppo import PPOController
from aero_rlmpc.envs import ConfigOverrides, overlay_config_dir
from aero_rlmpc.evaluation.manifest import STATUS_COMPLETED, read_manifest
from aero_rlmpc.evaluation.runner import read_records
from aero_rlmpc.experiments import experiment_config_from_config
from aero_rlmpc.experiments.runner import (
    JOB_COMPLETED,
    JOB_FAILED,
    JOB_MISSING,
    JOB_SKIPPED,
    EvalJob,
    JobOutcome,
    Plan,
    RunReport,
    build_plan,
    controller_factory,
    episodes_path,
    evaluation_done,
    execute,
    guarded,
    meta_path,
    run_eval_job,
    run_experiment,
    run_train_job,
    spawn_pool,
    write_json,
)
from aero_rlmpc.utils import ConfigError

Mapper = Callable[..., dict[str, Any]]


def tiny_plan(configs: Path, root: Path, experiment_mapping: Mapper, **changes: Any) -> Plan:
    document = experiment_mapping(
        controllers=["baseline", "mpc", "ppo", "hybrid"],
        training__seeds={"start": 0, "count": 1},
        training__fallback=None,
        **changes,
    )
    return build_plan(experiment_config_from_config(document), root, configs)


@pytest.fixture(scope="module")
def trained(
    tiny_experiment_configs: Path,
    tmp_path_factory: pytest.TempPathFactory,
    experiment_mapping: Mapper,
) -> tuple[Plan, Path]:
    root = tmp_path_factory.mktemp("tiny_run") / "out"
    plan = tiny_plan(tiny_experiment_configs, root, experiment_mapping)
    report = run_experiment(plan, "train")
    assert not report.failed
    return plan, root


def test_training_jobs_train_and_skip_completed_runs(trained: tuple[Plan, Path]) -> None:
    plan, _ = trained
    for job in plan.train_jobs:
        manifest = read_manifest(job.run_dir)
        assert manifest.status == STATUS_COMPLETED
        assert manifest.steps_completed == manifest.total_timesteps == 64
        assert manifest.controller == job.controller
        again = run_train_job(job)
        assert (again.status, again.detail) == (JOB_SKIPPED, "already completed")
        assert read_manifest(job.run_dir) == manifest


def test_a_completed_run_is_not_silently_reused_for_another_plan(
    trained: tuple[Plan, Path],
) -> None:
    plan, _ = trained
    job = plan.train_jobs[0]
    other_budget = dataclasses.replace(job, total_timesteps=128)
    with pytest.raises(ConfigError, match="another configuration or budget"):
        run_train_job(other_budget)
    other_config = dataclasses.replace(job, ppo=dataclasses.replace(job.ppo, clip_range=0.1))
    with pytest.raises(ConfigError, match="another configuration or budget"):
        run_train_job(other_config)
    hybrid = plan.train_jobs[1]
    assert hybrid.hybrid is not None
    residual = dataclasses.replace(hybrid.hybrid.residual, rho_beta=0.4)
    changed = dataclasses.replace(
        hybrid, hybrid=dataclasses.replace(hybrid.hybrid, residual=residual)
    )
    with pytest.raises(ConfigError, match="another configuration or budget"):
        run_train_job(changed)
    assert guarded(run_train_job, other_budget).status == JOB_FAILED


def interrupt(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    original = PPO.learn

    def partial(self: PPO, total_timesteps: int, **kwargs: Any) -> Any:
        if steps:
            original(self, total_timesteps=steps, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(PPO, "learn", partial)


@pytest.mark.parametrize("controller", ["ppo", "hybrid"])
def test_an_interrupted_run_resumes_from_its_checkpoint(
    tiny_experiment_configs: Path,
    tmp_path: Path,
    experiment_mapping: Mapper,
    monkeypatch: pytest.MonkeyPatch,
    controller: str,
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    job = next(item for item in plan.train_jobs if item.controller == controller)
    with monkeypatch.context() as patch:
        interrupt(patch, 32)
        with pytest.raises(KeyboardInterrupt):
            run_train_job(job)
    assert read_manifest(job.run_dir).status == "interrupted"
    outcome = run_train_job(job)
    assert outcome.status == JOB_COMPLETED
    assert "resumed from step 32" in outcome.detail
    manifest = read_manifest(job.run_dir)
    assert (manifest.status, manifest.steps_completed, manifest.resumes) == ("completed", 64, 1)


def test_a_run_interrupted_before_its_first_checkpoint_restarts(
    tiny_experiment_configs: Path,
    tmp_path: Path,
    experiment_mapping: Mapper,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    job = plan.train_jobs[0]
    with monkeypatch.context() as patch:
        interrupt(patch, 0)
        with pytest.raises(KeyboardInterrupt):
            run_train_job(job)
    assert read_manifest(job.run_dir).steps_completed == 0
    outcome = run_train_job(job)
    assert outcome.status == JOB_COMPLETED
    assert outcome.detail == "64 steps"
    assert read_manifest(job.run_dir).resumes == 0


def test_only_training_run_directories_are_ever_discarded(
    tiny_experiment_configs: Path,
    tmp_path: Path,
    experiment_mapping: Mapper,
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    job = plan.train_jobs[0]
    run_train_job(job)
    unrelated = tmp_path / "notes"
    unrelated.mkdir()
    (unrelated / "manifest.json").write_text("{}", encoding="utf-8")
    from aero_rlmpc.experiments.runner import _discard_run

    with pytest.raises(ConfigError, match="not a training run"):
        _discard_run(unrelated)
    bare = tmp_path / "ppo_seed9"
    bare.mkdir()
    with pytest.raises(ConfigError, match="not a training run"):
        _discard_run(bare)
    assert unrelated.is_dir()
    assert bare.is_dir()


def eval_job_for(plan: Plan, controller: str, seed: int | None = None) -> EvalJob:
    return next(
        job for job in plan.eval_jobs if job.controller == controller and job.training_seed == seed
    )


@pytest.mark.parametrize("controller", ["baseline", "mpc"])
def test_evaluation_writes_paired_episodes_and_resumes(
    tiny_experiment_configs: Path,
    tmp_path: Path,
    experiment_mapping: Mapper,
    controller: str,
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    job = eval_job_for(plan, controller)
    outcome = run_eval_job(job)
    assert (outcome.status, outcome.detail) == (JOB_COMPLETED, "2 split(s)")
    for split in ("id_test", "calm_nominal"):
        path = episodes_path(job.output_dir, controller, None, split)
        frame = read_records(path)
        assert len(frame) == 2
        assert set(frame["controller"]) == {controller}
        assert frame["training_seed"].isna().all()
        meta = json.loads(meta_path(path).read_text(encoding="utf-8"))
        assert meta["status"] == "completed"
        assert meta["n_episodes"] == 2
        assert meta["condition"] == "nominal"
        assert meta["training_seed"] is None
        assert meta["checkpoint"] is None
        assert meta["started_utc"] <= meta["ended_utc"]
        assert evaluation_done(job.output_dir, controller, None, split, 2)
        assert not evaluation_done(job.output_dir, controller, None, split, 3)
    again = run_eval_job(job)
    assert (again.status, again.detail) == (JOB_SKIPPED, "already evaluated")


def test_evaluation_redoes_splits_with_missing_or_damaged_metadata(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    job = eval_job_for(plan, "baseline")
    run_eval_job(job)
    path = episodes_path(job.output_dir, "baseline", None, "calm_nominal")
    other = episodes_path(job.output_dir, "baseline", None, "id_test")
    before = other.read_bytes()
    meta_path(path).write_text("{not json", encoding="utf-8")
    assert not evaluation_done(job.output_dir, "baseline", None, "calm_nominal", 2)
    outcome = run_eval_job(job)
    assert outcome.detail == "1 split(s)"
    assert other.read_bytes() == before
    meta_path(path).unlink()
    assert not evaluation_done(job.output_dir, "baseline", None, "calm_nominal", 2)
    run_eval_job(job)
    path.unlink()
    assert not evaluation_done(job.output_dir, "baseline", None, "calm_nominal", 2)


def test_learned_controllers_are_evaluated_after_training(trained: tuple[Plan, Path]) -> None:
    plan, _ = trained
    for controller in ("ppo", "hybrid"):
        job = eval_job_for(plan, controller, 0)
        outcome = run_eval_job(job)
        assert outcome.status == JOB_COMPLETED
        frame = read_records(episodes_path(job.output_dir, controller, 0, "calm_nominal"))
        assert set(frame["training_seed"]) == {0}
        meta = json.loads(
            meta_path(episodes_path(job.output_dir, controller, 0, "id_test")).read_text(
                encoding="utf-8"
            )
        )
        assert meta["checkpoint"] == "final"
        assert meta["run_dir"] == str(job.run_dir)


def test_evaluation_waits_for_a_completed_training_run(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    outcome = run_eval_job(eval_job_for(plan, "ppo", 0))
    assert outcome.status == JOB_MISSING
    assert "not completed" in outcome.detail


def test_evaluation_environment_overrides_leave_the_controller_nominal(
    tiny_experiment_configs: Path, tmp_path: Path, experiment_mapping: Mapper
) -> None:
    plan = tiny_plan(tiny_experiment_configs, tmp_path, experiment_mapping)
    job = eval_job_for(plan, "baseline")
    weak = overlay_config_dir(
        tiny_experiment_configs, tmp_path / "weak", ConfigOverrides(max_thrust=1.5)
    )
    stressed = dataclasses.replace(job, env_dir=weak, output_dir=tmp_path / "stressed")
    run_eval_job(job)
    run_eval_job(stressed)
    nominal = read_records(episodes_path(job.output_dir, "baseline", None, "calm_nominal"))
    changed = read_records(episodes_path(stressed.output_dir, "baseline", None, "calm_nominal"))
    assert not np.allclose(nominal["control_effort"], changed["control_effort"])
    controller = controller_factory("baseline", None, "final", tiny_experiment_configs)()
    assert isinstance(controller, BaselineController)
    meta = json.loads(
        meta_path(episodes_path(stressed.output_dir, "baseline", None, "calm_nominal")).read_text(
            encoding="utf-8"
        )
    )
    assert meta["env_config_dir"] == str(weak)
    assert meta["controller_config_dir"] == str(tiny_experiment_configs)


def test_controller_factory_builds_each_controller(
    trained: tuple[Plan, Path], tiny_experiment_configs: Path
) -> None:
    plan, _ = trained
    expected: dict[str, type[Controller]] = {
        "baseline": BaselineController,
        "mpc": MPCController,
        "ppo": PPOController,
        "hybrid": HybridController,
    }
    for name, kind in expected.items():
        job = eval_job_for(plan, name, 0 if name in ("ppo", "hybrid") else None)
        built = controller_factory(name, job.run_dir, "final", tiny_experiment_configs)()
        assert isinstance(built, kind)


def echo(outcome: JobOutcome) -> JobOutcome:
    return outcome


def double(job: int) -> JobOutcome:
    if job == 3:
        raise RuntimeError("boom")
    return JobOutcome("train", f"job{job}", JOB_COMPLETED, wall_seconds=float(job))


@dataclasses.dataclass(frozen=True)
class FakeJob:
    value: int
    kind: str = "train"

    @property
    def name(self) -> str:
        return f"fake{self.value}"


def fake_function(job: FakeJob) -> JobOutcome:
    if job.value == 3:
        raise RuntimeError("boom")
    return JobOutcome(job.kind, job.name, JOB_COMPLETED)


def test_guarded_converts_exceptions_into_failed_outcomes() -> None:
    failed = guarded(fake_function, FakeJob(3))  # type: ignore[arg-type]
    assert failed.status == JOB_FAILED
    assert failed.name == "fake3"
    assert "RuntimeError: boom" in failed.detail
    assert guarded(fake_function, FakeJob(1)).status == JOB_COMPLETED  # type: ignore[arg-type]


def test_execute_runs_jobs_sequentially_or_through_a_pool() -> None:
    jobs = [FakeJob(value) for value in range(5)]
    seen: list[str] = []
    sequential = execute(jobs, fake_function, 1, on_done=lambda item: seen.append(item.name))  # type: ignore[arg-type]
    assert [item.name for item in sequential] == [f"fake{i}" for i in range(5)]
    assert seen == [item.name for item in sequential]
    used: list[int] = []

    def factory(workers: int) -> ThreadPoolExecutor:
        used.append(workers)
        return ThreadPoolExecutor(max_workers=workers)

    pooled = execute(jobs, fake_function, 3, factory)  # type: ignore[arg-type]
    assert used == [3]
    assert sorted(item.name for item in pooled) == sorted(item.name for item in sequential)
    assert [item.status for item in pooled if item.name == "fake3"] == [JOB_FAILED]
    assert execute(jobs[:1], fake_function, 4, factory)[0].name == "fake0"  # type: ignore[arg-type]
    assert used == [3]
    assert execute([], fake_function, 2, factory) == []
    execute(jobs[:2], fake_function, 8, factory)  # type: ignore[arg-type]
    assert used == [3, 2]


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_execute_validates_the_worker_count(workers: Any) -> None:
    with pytest.raises(ValueError, match="workers"):
        execute([], fake_function, workers)


def test_spawn_pool_uses_the_spawn_start_method() -> None:
    pool = spawn_pool(2)
    try:
        assert pool._mp_context.get_start_method() == "spawn"  # type: ignore[attr-defined]
        assert pool._max_workers == 2  # type: ignore[attr-defined]
    finally:
        pool.shutdown()


def test_write_json_is_atomic_and_rejects_nan(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "doc.json"
    write_json(target, {"a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
    with pytest.raises(ValueError, match="Out of range"):
        write_json(target, {"a": float("nan")})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
    assert [path.name for path in target.parent.iterdir()] == ["doc.json"]


def test_run_report_lists_failed_and_missing_jobs() -> None:
    report = RunReport(
        ("train",),
        (
            JobOutcome("train", "a", JOB_COMPLETED),
            JobOutcome("train", "b", JOB_FAILED),
            JobOutcome("evaluate", "c", JOB_MISSING),
            JobOutcome("evaluate", "d", JOB_SKIPPED),
        ),
    )
    assert [item.name for item in report.failed] == ["b", "c"]
