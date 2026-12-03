from __future__ import annotations

import dataclasses
import json
import multiprocessing
import os
import re
import shutil
import tempfile
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from aero_rlmpc.controllers import (
    BaselineController,
    Controller,
    load_baseline_gains,
    load_mpc_config,
    load_mpc_controller,
)
from aero_rlmpc.controllers.hybrid import HybridController
from aero_rlmpc.controllers.ppo import PPOController
from aero_rlmpc.dynamics import load_vehicle_params
from aero_rlmpc.envs import ConfigOverrides, load_env_config, overlay_config_dir
from aero_rlmpc.evaluation.manifest import (
    STATUS_COMPLETED,
    cpu_info,
    git_commit,
    git_dirty,
    manifest_path,
    package_versions,
    read_manifest,
    timestamps,
)
from aero_rlmpc.evaluation.runner import (
    ControllerFactory,
    EvaluationSpec,
    evaluate,
    records_to_frame,
    split_seeds,
    write_records,
)
from aero_rlmpc.experiments.config import (
    CONTROLLERS,
    LEARNED_CONTROLLERS,
    NOMINAL_CONDITION,
    SWEEP_FACTORS,
    TRAINING_FACTORS,
    ExperimentConfig,
    check_against_splits,
)
from aero_rlmpc.training import (
    CONTROLLER_HYBRID,
    HybridTrainingConfig,
    PPOTrainingConfig,
    latest_checkpoint,
    load_hybrid_config,
    load_ppo_config,
    resolved_config,
    train_hybrid,
    train_ppo,
)
from aero_rlmpc.training.throughput import estimate_hours
from aero_rlmpc.utils import ConfigError, config_hash, load_seed_splits

STAGE_TRAIN = "train"
STAGE_EVALUATE = "evaluate"
STAGES = (STAGE_TRAIN, STAGE_EVALUATE, "all")
RUNS_DIR = "runs"
EVALUATION_DIR = "evaluation"
CONFIGS_DIR = "configs"
EXPERIMENT_MANIFEST = "experiment_manifest.json"
EVALUATION_META_SUFFIX = ".meta.json"
JOB_COMPLETED = "completed"
JOB_SKIPPED = "skipped"
JOB_FAILED = "failed"
JOB_MISSING = "missing_run"
RUN_NAME = re.compile(r"(ppo|hybrid)_seed(\d+)")
_SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class Condition:
    name: str
    factor: str | None
    level: Any
    controllers: tuple[str, ...]
    train: ConfigOverrides = dataclasses.field(default_factory=ConfigOverrides)
    evaluation: ConfigOverrides = dataclasses.field(default_factory=ConfigOverrides)
    residual: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    ppo: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class TrainJob:
    condition: str
    controller: str
    seed: int
    run_dir: Path
    config_dir: Path
    ppo: PPOTrainingConfig
    hybrid: HybridTrainingConfig | None
    total_timesteps: int

    kind: ClassVar[str] = "train"

    @property
    def name(self) -> str:
        return f"{self.condition}/{evaluation_stem(self.controller, self.seed)}"


@dataclass(frozen=True)
class EvalJob:
    condition: str
    controller: str
    training_seed: int | None
    run_dir: Path | None
    controller_dir: Path
    env_dir: Path
    checkpoint: str
    splits: tuple[tuple[str, int], ...]
    output_dir: Path

    kind: ClassVar[str] = "evaluate"

    @property
    def name(self) -> str:
        return f"{self.condition}/{evaluation_stem(self.controller, self.training_seed)}"


@dataclass(frozen=True)
class Plan:
    config: ExperimentConfig
    root: Path
    config_dir: Path
    source_root: Path | None
    conditions: tuple[Condition, ...]
    train_jobs: tuple[TrainJob, ...]
    eval_jobs: tuple[EvalJob, ...]
    base: Mapping[str, Any]


@dataclass(frozen=True)
class JobOutcome:
    kind: str
    name: str
    status: str
    detail: str = ""
    wall_seconds: float = 0.0


@dataclass(frozen=True)
class RunReport:
    stages: tuple[str, ...]
    outcomes: tuple[JobOutcome, ...]

    @property
    def failed(self) -> tuple[JobOutcome, ...]:
        return tuple(item for item in self.outcomes if item.status in (JOB_FAILED, JOB_MISSING))


def run_dir_for(root: Path, condition: str, controller: str, seed: int) -> Path:
    return root / RUNS_DIR / condition / f"{controller}_seed{seed}"


def evaluation_dir_for(root: Path, condition: str) -> Path:
    return root / EVALUATION_DIR / condition


def evaluation_stem(controller: str, training_seed: int | None) -> str:
    return controller if training_seed is None else f"{controller}_seed{training_seed}"


def episodes_path(output_dir: Path, controller: str, training_seed: int | None, split: str) -> Path:
    return output_dir / f"{evaluation_stem(controller, training_seed)}_{split}.csv"


def meta_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(EVALUATION_META_SUFFIX)


def _completed(run_dir: Path) -> bool:
    try:
        return read_manifest(run_dir).status == STATUS_COMPLETED
    except ConfigError:
        return False


def discover_runs(source_root: Path, controller: str) -> dict[int, Path]:
    folder = source_root / RUNS_DIR / NOMINAL_CONDITION
    found: dict[int, Path] = {}
    if folder.is_dir():
        for entry in sorted(folder.iterdir()):
            match = RUN_NAME.fullmatch(entry.name)
            if match and match.group(1) == controller and _completed(entry):
                found[int(match.group(2))] = entry
    return found


def _format_level(level: Any) -> str:
    return str(level).lower() if isinstance(level, bool) else str(level)


def base_values(
    config_dir: Path, ppo: PPOTrainingConfig, hybrid: HybridTrainingConfig
) -> dict[str, Any]:
    residual = hybrid.residual
    env = load_env_config(config_dir / "env" / "default.yaml")
    return {
        "rho_beta": residual.rho_beta,
        "residual_observation": "full" if residual.include_mpc_features else "reduced",
        "residual_init": "zero" if residual.zero_init else "default",
        "horizon": load_mpc_config(config_dir / "controllers" / "mpc.yaml").horizon,
        "actuator_lag": env.actuator.lag_time_constant,
        "learning_rate": ppo.learning_rate,
        "clip_range": ppo.clip_range,
        "ent_coef": ppo.ent_coef,
        "norm_reward": ppo.norm_reward,
        "max_thrust": load_vehicle_params(config_dir / "env" / "vehicle.yaml").max_thrust,
        "drag_scale": 1.0,
        "density_scale": 1.0,
    }


def _factor_condition(factor: str, level: Any, controllers: tuple[str, ...]) -> Condition:
    residual: dict[str, Any] = {}
    ppo: dict[str, Any] = {}
    train = ConfigOverrides()
    evaluation = ConfigOverrides()
    if factor == "rho_beta":
        residual = {"rho_beta": level}
    elif factor == "residual_observation":
        residual = {"include_mpc_features": level == "full"}
    elif factor == "residual_init":
        residual = {"zero_init": level == "zero"}
    elif factor == "horizon":
        train = ConfigOverrides(horizon=level)
    elif factor == "actuator_lag":
        train = ConfigOverrides(actuator_lag=level)
    elif factor in SWEEP_FACTORS:
        evaluation = ConfigOverrides(**{factor: level})
    else:
        ppo = {factor: level}
    return Condition(
        f"{factor}={_format_level(level)}",
        factor,
        level,
        controllers,
        train,
        evaluation,
        residual,
        ppo,
    )


def build_conditions(config: ExperimentConfig, base: Mapping[str, Any]) -> tuple[Condition, ...]:
    conditions = [Condition(NOMINAL_CONDITION, None, None, config.controllers)]
    grids: Mapping[str, tuple[Any, ...]] = config.ablations
    applicable: Mapping[str, tuple[str, ...]] = TRAINING_FACTORS
    if config.sensitivity is not None:
        grids = {name: getattr(config.sensitivity, name) for name in SWEEP_FACTORS}
        applicable = dict.fromkeys(SWEEP_FACTORS, CONTROLLERS)
    for factor, levels in grids.items():
        controllers = tuple(item for item in config.controllers if item in applicable[factor])
        conditions.extend(
            _factor_condition(factor, level, controllers)
            for level in levels
            if level != base[factor]
        )
    return tuple(conditions)


def _training_configs(
    condition: Condition, steps: int, ppo: PPOTrainingConfig, hybrid: HybridTrainingConfig
) -> tuple[PPOTrainingConfig, HybridTrainingConfig]:
    return (
        dataclasses.replace(ppo, total_timesteps=steps, **condition.ppo),
        HybridTrainingConfig(
            dataclasses.replace(hybrid.ppo, total_timesteps=steps, **condition.ppo),
            dataclasses.replace(hybrid.residual, **condition.residual),
        ),
    )


def _directories(root: Path, config_dir: Path, condition: Condition) -> tuple[Path, Path]:
    overlay = root / CONFIGS_DIR / condition.name
    controller_dir = config_dir if condition.train.is_default else overlay
    if condition.evaluation.is_default:
        return controller_dir, controller_dir
    return controller_dir, root / CONFIGS_DIR / f"{condition.name}.evaluation"


def _learned_runs(
    plan_seeds: Sequence[int],
    root: Path,
    condition: Condition,
    controller: str,
    source: Path | None,
) -> dict[int, Path]:
    if source is not None:
        return discover_runs(source, controller)
    return {seed: run_dir_for(root, condition.name, controller, seed) for seed in plan_seeds}


def build_plan(
    config: ExperimentConfig,
    root: str | os.PathLike[str],
    config_dir: str | os.PathLike[str],
    source_root: str | os.PathLike[str] | None = None,
) -> Plan:
    output, base_dir = Path(root), Path(config_dir)
    check_against_splits(config, load_seed_splits(base_dir / "env" / "splits.yaml"))
    source = None if source_root is None else Path(source_root)
    if (source is None) == (config.sensitivity is not None):
        raise ConfigError("only a sensitivity experiment has, and needs, a source output root")
    training = config.training
    ppo = load_ppo_config(base_dir / (training.ppo_config if training else "controllers/ppo.yaml"))
    hybrid = load_hybrid_config(
        base_dir / (training.hybrid_config if training else "controllers/hybrid.yaml")
    )
    base = base_values(base_dir, ppo, hybrid)
    conditions = build_conditions(config, base)
    steps = config.total_timesteps
    train_jobs: list[TrainJob] = []
    eval_jobs: list[EvalJob] = []
    for condition in conditions:
        controller_dir, env_dir = _directories(output, base_dir, condition)
        tuned = None if steps is None else _training_configs(condition, steps, ppo, hybrid)
        for controller in condition.controllers:
            runs: dict[int | None, Path | None] = {None: None}
            if controller in LEARNED_CONTROLLERS:
                runs = dict(_learned_runs(config.seeds, output, condition, controller, source))
            for seed, run_dir in runs.items():
                hybrid_run = controller == CONTROLLER_HYBRID
                if run_dir is not None and tuned is not None and steps is not None:
                    train_jobs.append(
                        TrainJob(
                            condition.name,
                            controller,
                            seed,  # type: ignore[arg-type]
                            run_dir,
                            controller_dir,
                            tuned[1].ppo if hybrid_run else tuned[0],
                            tuned[1] if hybrid_run else None,
                            steps,
                        )
                    )
                eval_jobs.append(
                    EvalJob(
                        condition.name,
                        controller,
                        seed,
                        run_dir,
                        controller_dir,
                        env_dir,
                        config.evaluation.checkpoint,
                        tuple(config.evaluation.splits.items()),
                        evaluation_dir_for(output, condition.name),
                    )
                )
    return Plan(
        config, output, base_dir, source, conditions, tuple(train_jobs), tuple(eval_jobs), base
    )


def validate_selection(
    plan: Plan, controllers: Sequence[str] | None, seeds: Sequence[int] | None
) -> None:
    if controllers is not None:
        unknown = sorted(set(controllers) - set(plan.config.controllers))
        if unknown:
            raise ConfigError(f"controllers {unknown} are not part of {plan.config.name!r}")
    if seeds is not None:
        known = {job.training_seed for job in plan.eval_jobs} - {None}
        unknown_seeds = sorted(set(seeds) - known)
        if unknown_seeds:
            raise ConfigError(f"seeds {unknown_seeds} are not planned; planned: {sorted(known)}")


_Job = TypeVar("_Job", TrainJob, EvalJob)


def select_jobs(
    jobs: Sequence[_Job], controllers: Sequence[str] | None, seeds: Sequence[int] | None
) -> list[_Job]:
    chosen = []
    for job in jobs:
        seed = job.seed if isinstance(job, TrainJob) else job.training_seed
        if controllers is not None and job.controller not in controllers:
            continue
        if seeds is not None and seed is not None and seed not in seeds:
            continue
        chosen.append(job)
    return chosen


def materialize(plan: Plan) -> None:
    for condition in plan.conditions:
        controller_dir, env_dir = _directories(plan.root, plan.config_dir, condition)
        overlay_config_dir(plan.config_dir, controller_dir, condition.train)
        overlay_config_dir(controller_dir, env_dir, condition.evaluation)


def write_json(path: Path, document: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with open(handle, "w", encoding="utf-8", newline="") as stream:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return path


def _discard_run(run_dir: Path) -> None:
    if not RUN_NAME.fullmatch(run_dir.name) or not manifest_path(run_dir).is_file():
        raise ConfigError(f"refusing to delete {run_dir}: it is not a training run directory")
    shutil.rmtree(run_dir)


def run_train_job(job: TrainJob) -> JobOutcome:
    started = time.perf_counter()
    resume = False
    if manifest_path(job.run_dir).exists():
        previous = read_manifest(job.run_dir)
        if previous.status == STATUS_COMPLETED:
            residual = None if job.hybrid is None else job.hybrid.residual
            expected = config_hash(resolved_config(job.ppo, job.config_dir, residual))
            if previous.config_hash != expected or previous.total_timesteps != job.total_timesteps:
                raise ConfigError(
                    f"{job.run_dir} was completed with another configuration or budget; "
                    "use a new output root to change the plan"
                )
            return JobOutcome(job.kind, job.name, JOB_SKIPPED, "already completed")
        if latest_checkpoint(job.run_dir) is None:
            _discard_run(job.run_dir)
        else:
            resume = True
    if job.hybrid is None:
        result = train_ppo(job.ppo, job.seed, job.run_dir, job.config_dir, resume)
    else:
        result = train_hybrid(job.hybrid, job.seed, job.run_dir, job.config_dir, resume)
    detail = f"{result.steps_completed} steps"
    if result.resumed_from is not None:
        detail += f", resumed from step {result.resumed_from}"
    return JobOutcome(job.kind, job.name, JOB_COMPLETED, detail, time.perf_counter() - started)


def controller_factory(
    controller: str, run_dir: Path | None, checkpoint: str, config_dir: Path
) -> ControllerFactory:
    def baseline() -> Controller:
        return BaselineController.from_config(
            load_baseline_gains(config_dir / "controllers" / "baseline.yaml"),
            load_env_config(config_dir / "env" / "default.yaml"),
            load_vehicle_params(config_dir / "env" / "vehicle.yaml"),
        )

    def mpc() -> Controller:
        return load_mpc_controller(config_dir)

    def ppo() -> Controller:
        return PPOController.from_run_dir(run_dir, checkpoint)  # type: ignore[arg-type]

    def hybrid() -> Controller:
        return HybridController.from_run_dir(
            run_dir,  # type: ignore[arg-type]
            checkpoint,
            config_dir=config_dir,
        )

    return {"baseline": baseline, "mpc": mpc, "ppo": ppo, "hybrid": hybrid}[controller]


def evaluation_done(
    output_dir: Path, controller: str, seed: int | None, split: str, n: int
) -> bool:
    path = episodes_path(output_dir, controller, seed, split)
    try:
        with open(meta_path(path), encoding="utf-8") as stream:
            meta = json.load(stream)
    except (OSError, ValueError):
        return False
    return bool(
        path.is_file() and meta.get("status") == JOB_COMPLETED and meta.get("n_episodes") == n
    )


def run_eval_job(job: EvalJob) -> JobOutcome:
    pending = [
        (split, episodes)
        for split, episodes in job.splits
        if not evaluation_done(job.output_dir, job.controller, job.training_seed, split, episodes)
    ]
    if not pending:
        return JobOutcome(job.kind, job.name, JOB_SKIPPED, "already evaluated")
    if job.run_dir is not None and not _completed(job.run_dir):
        return JobOutcome(job.kind, job.name, JOB_MISSING, f"{job.run_dir} is not completed")
    started = time.perf_counter()
    factory = controller_factory(job.controller, job.run_dir, job.checkpoint, job.controller_dir)
    for split, episodes in pending:
        began = time.perf_counter()
        started_utc, started_local = timestamps()
        seeds = split_seeds(split, episodes, job.env_dir)
        spec = EvaluationSpec(job.controller, split, seeds, job.training_seed)
        frame = records_to_frame(evaluate(factory, spec, job.env_dir))
        path = write_records(
            frame, episodes_path(job.output_dir, job.controller, job.training_seed, split)
        )
        ended_utc, ended_local = timestamps()
        write_json(
            meta_path(path),
            {
                "status": JOB_COMPLETED,
                "condition": job.condition,
                "controller": job.controller,
                "training_seed": job.training_seed,
                "split": split,
                "n_episodes": len(frame),
                "first_episode_seed": seeds[0],
                "last_episode_seed": seeds[-1],
                "checkpoint": job.checkpoint if job.run_dir is not None else None,
                "run_dir": None if job.run_dir is None else str(job.run_dir),
                "controller_config_dir": str(job.controller_dir),
                "env_config_dir": str(job.env_dir),
                "started_utc": started_utc,
                "started_local": started_local,
                "ended_utc": ended_utc,
                "ended_local": ended_local,
                "wall_seconds": time.perf_counter() - began,
            },
        )
    detail = f"{len(pending)} split(s)"
    return JobOutcome(job.kind, job.name, JOB_COMPLETED, detail, time.perf_counter() - started)


JobFunction = Callable[[Any], JobOutcome]
PoolFactory = Callable[[int], Executor]


def spawn_pool(workers: int) -> Executor:
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def guarded(function: JobFunction, job: TrainJob | EvalJob) -> JobOutcome:
    try:
        return function(job)
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        return JobOutcome(job.kind, job.name, JOB_FAILED, detail)


def execute(
    jobs: Sequence[TrainJob | EvalJob],
    function: JobFunction,
    workers: int = 1,
    pool_factory: PoolFactory = spawn_pool,
    on_done: Callable[[JobOutcome], None] | None = None,
) -> list[JobOutcome]:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    outcomes: list[JobOutcome] = []

    def finish(outcome: JobOutcome) -> None:
        outcomes.append(outcome)
        if on_done is not None:
            on_done(outcome)

    if workers == 1 or len(jobs) <= 1:
        for job in jobs:
            finish(guarded(function, job))
        return outcomes
    pool = pool_factory(min(workers, len(jobs)))
    try:
        futures = [pool.submit(guarded, function, job) for job in jobs]
        for future in as_completed(futures):
            finish(future.result())
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return outcomes


def _run_record(job: TrainJob) -> dict[str, Any]:
    record: dict[str, Any] = {
        "condition": job.condition,
        "controller": job.controller,
        "training_seed": job.seed,
        "run_dir": str(job.run_dir),
        "planned_total_timesteps": job.total_timesteps,
        "status": "not_started",
        "steps_completed": 0,
        "resumes": 0,
    }
    if manifest_path(job.run_dir).exists():
        try:
            manifest = read_manifest(job.run_dir)
        except ConfigError:
            return {**record, "status": "unreadable_manifest"}
        record.update(
            status=manifest.status,
            steps_completed=manifest.steps_completed,
            resumes=manifest.resumes,
            started_utc=manifest.started_utc,
            ended_utc=manifest.ended_utc,
            device=manifest.device,
        )
    return record


def experiment_state(plan: Plan) -> dict[str, Any]:
    runs = [_run_record(job) for job in plan.train_jobs]
    completed: dict[str, list[int]] = {}
    for record in runs:
        if record["status"] == STATUS_COMPLETED:
            key = f"{record['condition']}/{record['controller']}"
            completed.setdefault(key, []).append(record["training_seed"])
    evaluated: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for job in plan.eval_jobs:
        for split, episodes in job.splits:
            entry = {
                "condition": job.condition,
                "controller": job.controller,
                "training_seed": job.training_seed,
                "split": split,
                "n_episodes": episodes,
            }
            done = evaluation_done(
                job.output_dir, job.controller, job.training_seed, split, episodes
            )
            (evaluated if done else missing).append(entry)
    return {
        "training": {
            "runs": runs,
            "seeds_completed": {key: sorted(seeds) for key, seeds in sorted(completed.items())},
            "incomplete_runs": [item for item in runs if item["status"] != STATUS_COMPLETED],
        },
        "evaluation": {"completed": evaluated, "missing": missing},
    }


def _source_record(plan: Plan) -> dict[str, Any] | None:
    if plan.source_root is None:
        return None
    path = plan.source_root / EXPERIMENT_MANIFEST
    try:
        with open(path, encoding="utf-8") as stream:
            source = json.load(stream)
    except (OSError, ValueError):
        source = {}
    return {
        "name": plan.config.sensitivity.source if plan.config.sensitivity else None,
        "root": str(plan.source_root),
        "budget": source.get("budget"),
        "runs_found": {
            controller: sorted(discover_runs(plan.source_root, controller))
            for controller in LEARNED_CONTROLLERS
        },
    }


def build_experiment_manifest(
    plan: Plan, previous: Mapping[str, Any] | None = None, stage: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    config = plan.config
    now_utc, now_local = timestamps()
    created = (previous or {}).get("timestamps", {})
    stages = list((previous or {}).get("stages", []))
    if stage is not None:
        stages.append(dict(stage))
    seeds = list(config.seeds)
    return {
        "experiment": {
            "name": config.name,
            "kind": config.kind,
            "description": config.description,
            "config_hash": config.hash,
            "config": config.to_mapping(),
        },
        "budget": {
            "decision": config.budget,
            "planned_training_seeds": seeds,
            "planned_total_timesteps": config.total_timesteps,
            "note": "planned values only; actual steps and seeds are listed under training",
        },
        "source": _source_record(plan),
        "plan": {
            "conditions": [condition.name for condition in plan.conditions],
            "n_train_jobs": len(plan.train_jobs),
            "n_evaluation_jobs": len(plan.eval_jobs),
            "evaluation_splits": dict(config.evaluation.splits),
        },
        **experiment_state(plan),
        "provenance": {
            "git_commit": git_commit(),
            "git_dirty": git_dirty(),
            "packages": package_versions(),
            "cpu": cpu_info(),
            "config_dir": str(plan.config_dir),
            "output_root": str(plan.root),
        },
        "timestamps": {
            "timezone": "America/New_York",
            "created_utc": created.get("created_utc", now_utc),
            "created_local": created.get("created_local", now_local),
            "updated_utc": now_utc,
            "updated_local": now_local,
        },
        "stages": stages,
    }


def write_experiment_manifest(plan: Plan, stage: Mapping[str, Any] | None = None) -> Path:
    path = plan.root / EXPERIMENT_MANIFEST
    try:
        with open(path, encoding="utf-8") as stream:
            previous = json.load(stream)
    except (OSError, ValueError):
        previous = None
    return write_json(path, build_experiment_manifest(plan, previous, stage))


def run_experiment(
    plan: Plan,
    stage: str,
    workers: int = 1,
    *,
    controllers: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    pool_factory: PoolFactory = spawn_pool,
    on_done: Callable[[JobOutcome], None] | None = None,
) -> RunReport:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {list(STAGES)}, got {stage!r}")
    validate_selection(plan, controllers, seeds)
    materialize(plan)
    stages = (STAGE_TRAIN, STAGE_EVALUATE) if stage == "all" else (stage,)
    outcomes: list[JobOutcome] = []
    try:
        for name in stages:
            began_utc, _ = timestamps()
            jobs: Sequence[TrainJob | EvalJob] = select_jobs(
                plan.train_jobs if name == STAGE_TRAIN else plan.eval_jobs, controllers, seeds
            )
            function = run_train_job if name == STAGE_TRAIN else run_eval_job
            done = execute(jobs, function, workers, pool_factory, on_done)
            outcomes.extend(done)
            counts = {status: sum(item.status == status for item in done) for status in _STATUSES}
            ended_utc, _ = timestamps()
            write_experiment_manifest(
                plan,
                {
                    "stage": name,
                    "started_utc": began_utc,
                    "ended_utc": ended_utc,
                    "workers": workers,
                    "controllers": None if controllers is None else list(controllers),
                    "seeds": None if seeds is None else list(seeds),
                    "outcomes": counts,
                },
            )
    except BaseException:
        write_experiment_manifest(plan)
        raise
    return RunReport(stages, tuple(outcomes))


_STATUSES = (JOB_COMPLETED, JOB_SKIPPED, JOB_FAILED, JOB_MISSING)


@dataclass(frozen=True)
class RuntimeEstimate:
    workers: int
    training_hours: float
    evaluation_hours: float

    @property
    def total_hours(self) -> float:
        return self.training_hours + self.evaluation_hours


def load_throughput(path: str | os.PathLike[str]) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as stream:
            document = json.load(stream)
    except FileNotFoundError as exc:
        raise ConfigError(f"throughput file not found: {os.fspath(path)}") from exc
    except ValueError as exc:
        raise ConfigError(f"invalid JSON in {os.fspath(path)}: {exc}") from exc
    for key in ("c1", "c2", "c3", "c4"):
        entry = document.get(key) if isinstance(document, dict) else None
        if not isinstance(entry, dict) or not isinstance(
            entry.get("env_steps_per_second"), int | float
        ):
            raise ConfigError(f"{os.fspath(path)}: {key}.env_steps_per_second is missing")
    return dict(document)


_TRAINING_RATE = {"ppo": "c3", "hybrid": "c4"}
_EVALUATION_RATE = {"baseline": "c1", "ppo": "c1", "mpc": "c2", "hybrid": "c2"}


def _steps_per_episode(throughput: Mapping[str, Any], key: str) -> float:
    entry = throughput[key]
    steps, episodes = entry.get("steps"), entry.get("episodes")
    if not isinstance(steps, int | float) or not isinstance(episodes, int | float) or not episodes:
        raise ConfigError(f"throughput {key}: steps and episodes are required for evaluation time")
    return float(steps) / float(episodes)


def estimate_runtime(
    jobs_train: Sequence[TrainJob],
    jobs_eval: Sequence[EvalJob],
    throughput: Mapping[str, Any],
    workers: int = 1,
) -> RuntimeEstimate:
    serial_training = 0.0
    for job in jobs_train:
        rate = throughput[_TRAINING_RATE[job.controller]]["env_steps_per_second"]
        serial_training += estimate_hours(job.total_timesteps, 1, rate)
    serial_evaluation = 0.0
    for job in jobs_eval:
        key = _EVALUATION_RATE[job.controller]
        episodes = sum(count for _, count in job.splits)
        steps = max(1, round(episodes * _steps_per_episode(throughput, key)))
        serial_evaluation += estimate_hours(steps, 1, throughput[key]["env_steps_per_second"])
    parallel = max(1, min(workers, max(len(jobs_train), len(jobs_eval), 1)))
    return RuntimeEstimate(workers, serial_training / parallel, serial_evaluation / parallel)


def describe_plan(
    plan: Plan,
    train_jobs: Sequence[TrainJob],
    eval_jobs: Sequence[EvalJob],
    estimates: Sequence[RuntimeEstimate],
    throughput_path: str | os.PathLike[str],
    throughput: Mapping[str, Any],
) -> list[str]:
    config = plan.config
    lines = [
        f"experiment {config.name} (kind {config.kind})",
        f"configuration hash {config.hash}",
        f"output root {plan.root}",
    ]
    if config.budget is not None:
        lines.append(
            f"budget decision {config.budget}: {len(config.seeds)} training seed(s) x "
            f"{config.total_timesteps} steps"
        )
    lines.append(
        f"conditions ({len(plan.conditions)}): " + ", ".join(item.name for item in plan.conditions)
    )
    per_controller = {
        name: sum(job.controller == name for job in train_jobs) for name in LEARNED_CONTROLLERS
    }
    lines.append(
        f"training jobs: {len(train_jobs)} ("
        + ", ".join(f"{name} {count}" for name, count in per_controller.items())
        + ")"
    )
    episodes = sum(count for job in eval_jobs for _, count in job.splits)
    lines.append(f"evaluation jobs: {len(eval_jobs)}, {episodes} paired episodes in total")
    lines.append(
        "evaluation splits: "
        + ", ".join(f"{split} x {count}" for split, count in config.evaluation.splits.items())
    )
    for estimate in estimates:
        lines.append(
            f"estimate with {estimate.workers} worker(s): "
            f"training {estimate.training_hours:.2f} h, "
            f"evaluation {estimate.evaluation_hours:.2f} h, total {estimate.total_hours:.2f} h"
        )
    platform = throughput.get("platform", {}).get("cpu", {}).get("platform", "unknown machine")
    lines.append(
        f"estimates use the measured rates in {os.fspath(throughput_path)} "
        f"(benchmark date {throughput.get('date', 'unknown')}, {platform}); they assume linear "
        "scaling across workers, evaluation uses the C1 rate for baseline and PPO and the C2 rate "
        "for MPC and hybrid, and none of this is a measured result of this experiment"
    )
    return lines
