from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from stable_baselines3 import PPO

from aero_rlmpc.evaluation.manifest import read_manifest, write_manifest
from aero_rlmpc.training import (
    HybridTrainingConfig,
    PPOTrainingConfig,
    hybrid_config_to_mapping,
    ppo_config_to_mapping,
)


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "train_script", repo_root / "scripts" / "train.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config_path(tiny_config: PPOTrainingConfig, tmp_path: Path) -> Path:
    config = dataclasses.replace(tiny_config, total_timesteps=96)
    path = tmp_path / "ppo.yaml"
    path.write_text(yaml.safe_dump({"ppo": ppo_config_to_mapping(config)}), encoding="utf-8")
    return path


@pytest.fixture
def hybrid_config_path(tiny_hybrid_config: HybridTrainingConfig, tmp_path: Path) -> Path:
    ppo = dataclasses.replace(tiny_hybrid_config.ppo, total_timesteps=96, eval_freq=96)
    config = HybridTrainingConfig(ppo, tiny_hybrid_config.residual)
    path = tmp_path / "hybrid.yaml"
    path.write_text(yaml.safe_dump(hybrid_config_to_mapping(config)), encoding="utf-8")
    return path


def interrupt_after_one_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    original = PPO.learn

    def partial(self: PPO, total_timesteps: int, **kwargs: Any) -> Any:
        original(self, total_timesteps=32, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(PPO, "learn", partial)


def test_fresh_run_trains_and_reports(
    script: ModuleType, config_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "run"
    code = script.main(["--config", str(config_path), "--seed", "3", "--run-dir", str(run_dir)])
    assert code == 0
    manifest = read_manifest(run_dir)
    assert manifest.status == "completed"
    assert manifest.training_seed == 3
    assert manifest.steps_completed == 96
    assert manifest.config_dir is not None
    assert (run_dir / "final" / "model.zip").is_file()
    printed = capsys.readouterr().out
    assert "ppo seed 3: 96 steps, status completed" in printed
    assert "validation at 96 steps" in printed


def test_total_timesteps_and_generic_overrides(
    script: ModuleType, config_path: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    code = script.main(
        [
            "--config",
            str(config_path),
            "--run-dir",
            str(run_dir),
            "--total-timesteps",
            "32",
            "--override",
            "ppo.training.eval_episodes=2",
            "--controller",
            "ppo",
        ]
    )
    assert code == 0
    assert read_manifest(run_dir).steps_completed == 32
    assert read_manifest(run_dir).training_seed == 0
    curve = (run_dir / "learning_curve.csv").read_text(encoding="utf-8").splitlines()
    assert curve[1].split(",")[1] == "2"


def test_defaults_use_repository_paths(
    script: ModuleType, repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = script.build_parser().parse_args([])
    assert arguments.config is None
    assert arguments.controller is None
    assert arguments.resume is None
    assert repo_root / "configs" / "controllers" / "ppo.yaml" == script.DEFAULT_CONFIG
    assert script.CONTROLLERS.keys() == {"ppo", "hybrid"}
    assert script.DEFAULT_CONFIGS["ppo"] == script.DEFAULT_CONFIG
    assert script.DEFAULT_CONFIGS["hybrid"] == repo_root / "configs" / "controllers" / "hybrid.yaml"
    assert script.DEFAULT_CONFIGS["hybrid"].is_file()
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    overrides = [
        "ppo.training.total_timesteps=32",
        "ppo.hyperparameters.n_steps=32",
        "ppo.hyperparameters.n_epochs=1",
        "ppo.hyperparameters.batch_size=16",
        "ppo.training.checkpoint_freq=32",
        "ppo.training.eval_freq=32",
        "ppo.training.eval_episodes=1",
        "ppo.conditions.train_split=calm_nominal",
        "ppo.conditions.validation_split=calm_nominal",
    ]
    argv = ["--config-dir", str(repo_root / "configs")]
    for item in overrides:
        argv += ["--override", item]
    assert script.main(argv) == 0
    run_dir = tmp_path / "results" / "raw" / "ppo_seed0"
    assert read_manifest(run_dir).status == "completed"


def test_resume_accepts_just_the_run_directory(
    script: ModuleType,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "run"
    with monkeypatch.context() as patch:
        interrupt_after_one_rollout(patch)
        code = script.main(["--config", str(config_path), "--seed", "2", "--run-dir", str(run_dir)])
    assert code == 130
    assert f"--resume {run_dir}" in capsys.readouterr().out
    assert read_manifest(run_dir).status == "interrupted"
    assert script.main(["--resume", str(run_dir)]) == 0
    manifest = read_manifest(run_dir)
    assert manifest.status == "completed"
    assert manifest.steps_completed == 96
    assert manifest.resumes == 1
    assert manifest.training_seed == 2
    assert "status completed" in capsys.readouterr().out


def test_resume_without_a_path_uses_run_dir(
    script: ModuleType, config_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    with monkeypatch.context() as patch:
        interrupt_after_one_rollout(patch)
        script.main(["--config", str(config_path), "--run-dir", str(run_dir)])
    args = ["--resume", "--run-dir", str(run_dir), "--seed", "0", "--controller", "ppo"]
    assert script.main(args) == 0
    assert read_manifest(run_dir).steps_completed == 96
    explicit = ["--resume", str(run_dir), "--run-dir", str(run_dir), "--config-dir"]
    assert script.main([*explicit, str(Path(read_manifest(run_dir).config_dir or ""))]) == 0


@pytest.mark.parametrize(
    "extra",
    [
        ["--config", "x.yaml"],
        ["--override", "ppo.training.n_envs=2"],
        ["--total-timesteps", "10"],
        ["--seed", "9"],
        ["--run-dir", "elsewhere"],
    ],
)
def test_resume_rejects_conflicting_arguments(
    script: ModuleType, config_path: Path, tmp_path: Path, extra: list[str]
) -> None:
    run_dir = tmp_path / "run"
    script.main(
        ["--config", str(config_path), "--total-timesteps", "32", "--run-dir", str(run_dir)]
    )
    with pytest.raises(SystemExit):
        script.main(["--resume", str(run_dir), *extra])


def test_resume_needs_a_directory_that_holds_a_run(script: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        script.main(["--resume"])
    with pytest.raises(SystemExit):
        script.main(["--resume", str(tmp_path / "missing")])


def test_resume_rejects_a_different_controller(
    script: ModuleType, config_path: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    script.main(
        ["--config", str(config_path), "--total-timesteps", "32", "--run-dir", str(run_dir)]
    )
    manifest = read_manifest(run_dir)
    write_manifest(run_dir, dataclasses.replace(manifest, controller="hybrid"))
    with pytest.raises(SystemExit):
        script.main(["--resume", str(run_dir), "--controller", "ppo"])


def test_existing_and_invalid_runs_are_reported_as_usage_errors(
    script: ModuleType, config_path: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    arguments = ["--config", str(config_path), "--total-timesteps", "32", "--run-dir", str(run_dir)]
    assert script.main(arguments) == 0
    with pytest.raises(SystemExit):
        script.main(arguments)
    with pytest.raises(SystemExit):
        script.main(
            ["--config", str(config_path), "--run-dir", str(tmp_path / "other"), "--seed", "-1"]
        )
    with pytest.raises(SystemExit):
        script.main(["--config", str(tmp_path / "missing.yaml"), "--run-dir", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        script.main(["--controller", "lqr"])


def test_hybrid_run_trains_and_reports(
    script: ModuleType,
    hybrid_config_path: Path,
    fast_configs: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "run"
    code = script.main(
        [
            "--config",
            str(hybrid_config_path),
            "--controller",
            "hybrid",
            "--seed",
            "4",
            "--run-dir",
            str(run_dir),
            "--config-dir",
            str(fast_configs),
        ]
    )
    assert code == 0
    manifest = read_manifest(run_dir)
    assert (manifest.controller, manifest.status, manifest.training_seed) == (
        "hybrid",
        "completed",
        4,
    )
    assert manifest.steps_completed == 96
    assert manifest.details["residual"] == {"rho_beta": 0.2, "sigma0": 0.1}
    printed = capsys.readouterr().out
    assert "hybrid seed 4: 96 steps, status completed" in printed
    assert "validation at 96 steps" in printed


def test_hybrid_defaults_use_the_hybrid_yaml_and_residual_overrides(
    script: ModuleType, fast_configs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    overrides = [
        "ppo.training.total_timesteps=32",
        "ppo.hyperparameters.n_steps=32",
        "ppo.hyperparameters.n_epochs=1",
        "ppo.hyperparameters.batch_size=16",
        "ppo.training.checkpoint_freq=32",
        "ppo.training.eval_freq=32",
        "ppo.training.eval_episodes=1",
        "ppo.conditions.train_split=calm_nominal",
        "ppo.conditions.validation_split=calm_nominal",
        "residual.rho_beta=0.1",
    ]
    argv = ["--controller", "hybrid", "--config-dir", str(fast_configs)]
    for item in overrides:
        argv += ["--override", item]
    assert script.main(argv) == 0
    run_dir = tmp_path / "results" / "raw" / "hybrid_seed0"
    manifest = read_manifest(run_dir)
    assert manifest.controller == "hybrid"
    assert manifest.details["residual"] == {"rho_beta": 0.1, "sigma0": 0.1}


def test_hybrid_resume_accepts_just_the_run_directory(
    script: ModuleType,
    hybrid_config_path: Path,
    fast_configs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "run"
    arguments = [
        "--config",
        str(hybrid_config_path),
        "--controller",
        "hybrid",
        "--run-dir",
        str(run_dir),
        "--config-dir",
        str(fast_configs),
    ]
    with monkeypatch.context() as patch:
        interrupt_after_one_rollout(patch)
        assert script.main(arguments) == 130
    assert f"--resume {run_dir}" in capsys.readouterr().out
    assert read_manifest(run_dir).status == "interrupted"
    assert script.main(["--resume", str(run_dir)]) == 0
    manifest = read_manifest(run_dir)
    assert (manifest.controller, manifest.status, manifest.resumes) == ("hybrid", "completed", 1)
    assert manifest.steps_completed == 96
    assert "hybrid seed 0: 96 steps, status completed" in capsys.readouterr().out


def test_hybrid_configuration_errors_are_usage_errors(
    script: ModuleType, hybrid_config_path: Path, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit):
        script.main(
            [
                "--controller",
                "hybrid",
                "--config",
                str(hybrid_config_path),
                "--run-dir",
                str(tmp_path / "run"),
                "--override",
                "ppo.policy.log_std_init=0.0",
            ]
        )
    assert not (tmp_path / "run").exists()


def test_resume_rejects_unsupported_controllers(
    script: ModuleType, config_path: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    script.main(
        ["--config", str(config_path), "--total-timesteps", "32", "--run-dir", str(run_dir)]
    )
    write_manifest(run_dir, dataclasses.replace(read_manifest(run_dir), controller="lqr"))
    with pytest.raises(SystemExit):
        script.main(["--resume", str(run_dir)])
