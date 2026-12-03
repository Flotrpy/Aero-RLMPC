from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from aero_rlmpc.experiments.runner import JOB_FAILED, JobOutcome, RunReport, load_throughput
from aero_rlmpc.training.throughput import estimate_hours


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_experiment_script", repo_root / "scripts" / "run_experiment.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(script: ModuleType, *arguments: object) -> int:
    return script.main([str(item) for item in arguments])


def experiment(path: Path) -> str:
    return str(path / "configs" / "experiments")


def test_dry_run_prints_the_plan_and_estimate_for_the_main_experiment(
    script: ModuleType, repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "out"
    status = run(
        script,
        "--config",
        repo_root / "configs" / "experiments" / "main.yaml",
        "--dry-run",
        "--workers",
        4,
        "--output-root",
        root,
    )
    output = capsys.readouterr().out
    assert status == 0
    assert not root.exists()
    assert "experiment main (kind main)" in output
    assert "budget decision target: 10 training seed(s) x 1000000 steps" in output
    assert "conditions (1): nominal" in output
    assert "training jobs: 20 (ppo 10, hybrid 10)" in output
    assert "evaluation jobs: 22, 18700 paired episodes in total" in output
    throughput = load_throughput(repo_root / "results" / "benchmarks" / "throughput.json")
    training = sum(
        estimate_hours(1_000_000, 10, throughput[key]["env_steps_per_second"])
        for key in ("c3", "c4")
    )
    assert f"estimate with 1 worker(s): training {training:.2f} h" in output
    assert f"estimate with 4 worker(s): training {training / 4:.2f} h" in output
    assert "none of this is a measured result" in output


def test_dry_run_with_one_worker_prints_a_single_estimate_and_honours_filters(
    script: ModuleType, repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = run(
        script,
        "--config",
        repo_root / "configs" / "experiments" / "main.yaml",
        "--dry-run",
        "--controllers",
        "hybrid",
        "--seeds",
        0,
        1,
        "--output-root",
        tmp_path,
    )
    output = capsys.readouterr().out
    assert status == 0
    assert "training jobs: 2 (ppo 0, hybrid 2)" in output
    assert "evaluation jobs: 2" in output
    assert output.count("estimate with") == 1


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("pilot", "conditions (6): nominal, rho_beta=0.05"),
        ("ablations", "budget decision fallback_both: 5 training seed(s) x 500000 steps"),
    ],
)
def test_dry_run_of_the_other_experiments(
    script: ModuleType,
    repo_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    expected: str,
) -> None:
    run(
        script,
        "--config",
        repo_root / "configs" / "experiments" / f"{name}.yaml",
        "--dry-run",
        "--output-root",
        tmp_path,
    )
    assert expected in capsys.readouterr().out


def test_dry_run_of_the_sensitivity_experiment_uses_the_source_runs(
    script: ModuleType, repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(
        script,
        "--config",
        repo_root / "configs" / "experiments" / "sensitivity.yaml",
        "--dry-run",
        "--output-root",
        tmp_path / "out",
        "--source-root",
        tmp_path / "nothing",
    )
    output = capsys.readouterr().out
    assert "training jobs: 0 (ppo 0, hybrid 0)" in output
    assert "conditions (8): nominal, max_thrust=1.5" in output
    assert "evaluation jobs: 16, 3200 paired episodes in total" in output


def test_sensitivity_defaults_to_the_main_raw_results(
    script: ModuleType, repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(
        script,
        "--config",
        repo_root / "configs" / "experiments" / "sensitivity.yaml",
        "--dry-run",
        "--output-root",
        tmp_path / "out",
    )
    assert "experiment sensitivity (kind sensitivity)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--workers", "0"], "--workers must be at least 1"),
        (["--seeds", "99"], "not planned"),
        (["--throughput", "missing.json"], "throughput file not found"),
    ],
)
def test_invalid_invocations_fail_with_a_usage_error(
    script: ModuleType,
    repo_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as raised:
        run(
            script,
            "--config",
            repo_root / "configs" / "experiments" / "main.yaml",
            "--dry-run",
            "--output-root",
            tmp_path,
            *arguments,
        )
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


def test_unknown_controller_and_missing_config_are_rejected(
    script: ModuleType, repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main = repo_root / "configs" / "experiments" / "main.yaml"
    with pytest.raises(SystemExit):
        run(script, "--config", main, "--controllers", "lqr")
    with pytest.raises(SystemExit):
        run(script, "--config", tmp_path / "missing.yaml", "--dry-run")
    assert "not found" in capsys.readouterr().err
    pilot = repo_root / "configs" / "experiments" / "pilot.yaml"
    with pytest.raises(SystemExit):
        run(script, "--config", pilot, "--controllers", "baseline", "--dry-run", "--seeds", "5")


@pytest.fixture
def tiny_config_file(tmp_path: Path, experiment_mapping: Callable[..., dict[str, Any]]) -> Path:
    path = tmp_path / "tiny.yaml"
    document = experiment_mapping(evaluation__splits={"calm_nominal": 1})
    path.write_text(yaml.safe_dump({"experiment": document}), encoding="utf-8")
    return path


def test_running_the_script_evaluates_and_records_a_manifest(
    script: ModuleType,
    tiny_config_file: Path,
    tiny_experiment_configs: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "out"
    arguments = (
        "--config",
        tiny_config_file,
        "--config-dir",
        tiny_experiment_configs,
        "--output-root",
        root,
        "--summary-dir",
        tmp_path / "summary",
        "--controllers",
        "baseline",
        "mpc",
    )
    assert run(script, *arguments) == 0
    output = capsys.readouterr().out
    assert "[completed] evaluate nominal/baseline 1 split(s)" in output
    assert "[completed] evaluate nominal/mpc 1 split(s)" in output
    assert "stages train, evaluate, analyze: 2 job(s), 0 failed" in output
    assert f"summary report: {tmp_path / 'summary' / 'report.md'}" in output
    assert f"manifest {root / 'experiment_manifest.json'}" in output
    manifest = json.loads((root / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert manifest["experiment"]["name"] == "tiny"
    assert run(script, *arguments, "--stage", "evaluate") == 0
    assert "[skipped] evaluate nominal/baseline already evaluated" in capsys.readouterr().out


def test_failed_jobs_give_a_nonzero_exit_status(
    script: ModuleType,
    tiny_config_file: Path,
    tiny_experiment_configs: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing = JobOutcome("train", "nominal/ppo_seed0", JOB_FAILED, "boom")
    monkeypatch.setattr(
        script, "run_experiment", lambda *args, **kwargs: RunReport(("train",), (failing,))
    )
    status = run(
        script,
        "--config",
        tiny_config_file,
        "--config-dir",
        tiny_experiment_configs,
        "--output-root",
        tmp_path / "out",
    )
    captured = capsys.readouterr()
    assert status == 1
    assert "FAILED train nominal/ppo_seed0: boom" in captured.err
    assert "1 job(s), 1 failed" in captured.out


def test_keyboard_interrupt_explains_how_to_resume(
    script: ModuleType,
    tiny_config_file: Path,
    tiny_experiment_configs: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stop(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "run_experiment", stop)
    status = run(
        script,
        "--config",
        tiny_config_file,
        "--config-dir",
        tiny_experiment_configs,
        "--output-root",
        tmp_path / "out",
    )
    assert status == 130
    assert "run the same command again" in capsys.readouterr().out
