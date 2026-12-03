from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.evaluation.manifest import read_manifest
from aero_rlmpc.evaluation.runner import read_records
from aero_rlmpc.experiments import experiment_config_from_config
from aero_rlmpc.experiments.runner import build_plan, episodes_path, run_experiment


@pytest.mark.slow
def test_independent_seed_jobs_run_in_parallel_spawned_processes(
    tiny_experiment_configs: Path,
    tmp_path: Path,
    experiment_mapping: Callable[..., dict[str, Any]],
) -> None:
    document = experiment_mapping(evaluation__splits={"calm_nominal": 2})
    serial_plan = build_plan(
        experiment_config_from_config(document), tmp_path / "serial", tiny_experiment_configs
    )
    parallel_plan = build_plan(
        experiment_config_from_config(document), tmp_path / "parallel", tiny_experiment_configs
    )
    serial = run_experiment(serial_plan, "all", workers=1, summary_dir=tmp_path / "s1")
    parallel = run_experiment(parallel_plan, "all", workers=2, summary_dir=tmp_path / "s2")
    assert not serial.failed
    assert not parallel.failed
    assert sorted(item.name for item in serial.outcomes) == sorted(
        item.name for item in parallel.outcomes
    )
    for job in parallel_plan.train_jobs:
        assert read_manifest(job.run_dir).status == "completed"
    for job in parallel_plan.eval_jobs:
        args = (job.controller, job.training_seed, "calm_nominal")
        paired = read_records(episodes_path(job.output_dir, *args))
        reference = read_records(
            episodes_path(tmp_path / "serial" / "evaluation" / "nominal", *args)
        )
        columns = [
            name for name in paired.columns if not name.endswith(("_time_mean", "_time_p95"))
        ]
        assert paired[columns].equals(reference[columns])
