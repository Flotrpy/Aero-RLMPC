from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from aero_rlmpc.controllers import ResidualConfig, load_mpc_controller
from aero_rlmpc.envs import ResidualActionWrapper, make_env
from aero_rlmpc.evaluation.manifest import read_manifest
from aero_rlmpc.evaluation.rollout import run_episode
from aero_rlmpc.training import train as train_module
from aero_rlmpc.training.checkpoints import list_checkpoints, load_checkpoint_state
from aero_rlmpc.training.config import PPOTrainingConfig, ppo_config_to_mapping
from aero_rlmpc.training.envs import (
    TrainingEnvFactory,
    ValidationEnvFactory,
    make_training_vec_env,
    make_validation_vec_env,
)
from aero_rlmpc.training.hybrid_config import HybridTrainingConfig
from aero_rlmpc.training.train import (
    load_hybrid_run_config,
    resolved_config,
    train_hybrid,
    train_ppo,
)
from aero_rlmpc.utils import ConfigError, config_hash


@pytest.fixture
def hybrid_config(tiny_hybrid_config: HybridTrainingConfig) -> HybridTrainingConfig:
    return dataclasses.replace(
        tiny_hybrid_config, ppo=dataclasses.replace(tiny_hybrid_config.ppo, eval_freq=64)
    )


def read_curve(run_dir: Path) -> list[list[str]]:
    lines = (run_dir / "learning_curve.csv").read_text(encoding="utf-8").splitlines()
    return [line.split(",") for line in lines[1:]]


def interrupt_after(monkeypatch: pytest.MonkeyPatch, steps: int, error: BaseException) -> None:
    original = PPO.learn

    def partial(self: PPO, total_timesteps: int, **kwargs: Any) -> Any:
        original(self, total_timesteps=steps, **kwargs)
        raise error

    monkeypatch.setattr(PPO, "learn", partial)


def test_fresh_hybrid_run_writes_all_artifacts(
    hybrid_config: HybridTrainingConfig, fast_configs: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    result = train_hybrid(hybrid_config, 0, run_dir, config_dir=fast_configs)
    assert result.steps_completed == 64
    assert result.resumed_from is None
    assert result.final.model_path.is_file()
    assert result.final.normalization_path.is_file()
    assert [item.step for item in list_checkpoints(run_dir)] == [32, 64]
    manifest = read_manifest(run_dir)
    assert manifest == result.manifest
    assert manifest.controller == "hybrid"
    assert manifest.status == "completed"
    assert manifest.details["residual"] == {"rho_beta": 0.2, "sigma0": 0.1}
    assert manifest.details["validation_seed_split"] == "validation"
    assert manifest.config_hash == config_hash(
        resolved_config(hybrid_config.ppo, fast_configs, hybrid_config.residual)
    )
    assert load_hybrid_run_config(run_dir) == hybrid_config
    with open(result.final.normalization_path, "rb") as handle:
        assert pickle.load(handle).obs_rms.mean.shape == (16,)
    assert PPO.load(result.final.model_path, device="cpu").observation_space.shape == (16,)


def test_initial_validation_point_matches_the_mpc_controller(
    hybrid_config: HybridTrainingConfig, fast_configs: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    train_hybrid(hybrid_config, 0, run_dir, config_dir=fast_configs)
    rows = read_curve(run_dir)
    assert [int(row[0]) for row in rows] == [0, 64]
    seed = int(rows[0][5])
    reference = run_episode(
        make_env("calm_nominal", fast_configs), load_mpc_controller(fast_configs), seed
    )
    assert rows[0][5] == rows[0][6] == str(seed)
    assert float(rows[0][2]) == float(reference.success)
    assert float(rows[0][3]) == pytest.approx(reference.total_reward, rel=1e-5)
    assert float(rows[0][4]) == reference.steps


def test_hybrid_training_uses_the_residual_interface(
    hybrid_config: HybridTrainingConfig, fast_configs: Path
) -> None:
    venv = make_training_vec_env(
        hybrid_config.ppo, 0, config_dir=fast_configs, residual=hybrid_config.residual
    )
    assert venv.observation_space.shape == (16,)
    assert venv.action_space.shape == (2,)
    assert venv.reset().shape == (1, 16)
    assert isinstance(venv.venv.envs[0], ResidualActionWrapper)  # type: ignore[attr-defined]
    validation = make_validation_vec_env(
        hybrid_config.ppo, venv, fast_configs, residual=hybrid_config.residual
    )
    assert validation.reset().shape == (1, 16)
    assert validation.obs_rms is venv.obs_rms
    venv.close()
    validation.close()


def test_factories_choose_the_policy_interface(fast_configs: Path) -> None:
    plain = TrainingEnvFactory("calm_nominal", fast_configs, 0, 0, 0)()
    hybrid = TrainingEnvFactory("calm_nominal", fast_configs, 0, 0, 0, ResidualConfig())()
    checked = ValidationEnvFactory("calm_nominal", fast_configs, (50_000,), ResidualConfig())()
    assert not isinstance(plain, ResidualActionWrapper)
    assert isinstance(hybrid, ResidualActionWrapper)
    assert isinstance(checked, ResidualActionWrapper)
    assert hybrid.config == ResidualConfig()
    assert plain.observation_space.shape == (7,)


def test_resume_continues_the_step_counter_and_restores_statistics(
    hybrid_config: HybridTrainingConfig,
    fast_configs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = dataclasses.replace(
        hybrid_config, ppo=dataclasses.replace(hybrid_config.ppo, total_timesteps=96)
    )
    run_dir = tmp_path / "run"
    with monkeypatch.context() as patch:
        interrupt_after(patch, 32, KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            train_hybrid(config, 0, run_dir, config_dir=fast_configs)
    assert read_manifest(run_dir).status == "interrupted"
    checkpoint = list_checkpoints(run_dir)[0]
    with open(checkpoint.normalization_path, "rb") as handle:
        stored = pickle.load(handle)
    restored = make_training_vec_env(
        config.ppo,
        0,
        config_dir=fast_configs,
        normalization_path=checkpoint.normalization_path,
        residual=config.residual,
    )
    np.testing.assert_array_equal(restored.obs_rms.mean, stored.obs_rms.mean)
    assert restored.obs_rms.count == stored.obs_rms.count
    restored.close()
    seen: list[dict[str, Any]] = []
    original = train_module.restore_rng_state
    monkeypatch.setattr(
        train_module, "restore_rng_state", lambda state: (seen.append(state), original(state))
    )
    result = train_hybrid(config, 0, run_dir, config_dir=fast_configs, resume=True)
    assert seen == [load_checkpoint_state(checkpoint)["rng"]]
    assert result.resumed_from == 32
    assert result.steps_completed == 96
    manifest = read_manifest(run_dir)
    assert (manifest.status, manifest.resumes, manifest.controller) == ("completed", 1, "hybrid")
    assert [int(row[0]) for row in read_curve(run_dir)] == [0, 32, 64, 96]
    with open(result.final.normalization_path, "rb") as handle:
        assert pickle.load(handle).obs_rms.count >= stored.obs_rms.count + 64
    final = PPO.load(result.final.model_path, device="cpu")
    assert final.num_timesteps == 96
    assert torch.count_nonzero(final.policy.action_net.weight) > 0


def test_resume_does_not_zero_the_trained_head(
    hybrid_config: HybridTrainingConfig, fast_configs: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    train_hybrid(hybrid_config, 0, run_dir, config_dir=fast_configs)
    saved = PPO.load(list_checkpoints(run_dir)[-1].model_path, device="cpu")
    assert torch.count_nonzero(saved.policy.action_net.weight) > 0
    again = train_hybrid(hybrid_config, 0, run_dir, config_dir=fast_configs, resume=True)
    resumed = PPO.load(again.final.model_path, device="cpu")
    assert torch.equal(saved.policy.action_net.weight, resumed.policy.action_net.weight)


def test_resume_refuses_changed_residual_or_mpc_settings(
    hybrid_config: HybridTrainingConfig, fast_configs: Path, tmp_path: Path, repo_root: Path
) -> None:
    run_dir = tmp_path / "run"
    train_hybrid(hybrid_config, 0, run_dir, config_dir=fast_configs)
    changed = HybridTrainingConfig(hybrid_config.ppo, ResidualConfig(rho_beta=0.5))
    with pytest.raises(ConfigError, match="configuration changed"):
        train_hybrid(changed, 0, run_dir, config_dir=fast_configs, resume=True)
    with pytest.raises(ConfigError, match="configuration changed"):
        train_hybrid(hybrid_config, 0, run_dir, config_dir=repo_root / "configs", resume=True)
    with pytest.raises(ConfigError, match="not 'ppo'"):
        train_hybrid(
            hybrid_config, 0, run_dir, config_dir=fast_configs, resume=True, controller="ppo"
        )


def test_hybrid_runs_are_not_resumable_as_ppo_runs(
    hybrid_config: HybridTrainingConfig, fast_configs: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    train_hybrid(hybrid_config, 0, run_dir, config_dir=fast_configs)
    with pytest.raises(ConfigError, match="'hybrid' run"):
        train_ppo(hybrid_config.ppo, 0, run_dir, config_dir=fast_configs, resume=True)


def test_train_hybrid_requires_a_hybrid_configuration(
    tiny_config: PPOTrainingConfig, tmp_path: Path
) -> None:
    with pytest.raises(TypeError, match="HybridTrainingConfig"):
        train_hybrid(tiny_config, 0, tmp_path / "run")  # type: ignore[arg-type]
    assert not (tmp_path / "run").exists()


def test_resolved_config_adds_the_residual_and_controller_sections(
    tiny_config: PPOTrainingConfig, repo_root: Path
) -> None:
    plain = resolved_config(tiny_config)
    assert set(plain) == {"ppo", "env"}
    hybrid = resolved_config(tiny_config, residual=ResidualConfig(rho_beta=0.1, sigma0=0.2))
    assert hybrid["residual"] == {"rho_beta": 0.1, "sigma0": 0.2}
    assert hybrid["ppo"] == ppo_config_to_mapping(tiny_config)
    assert set(hybrid["controllers"]) == {"mpc", "baseline"}
    assert hybrid["controllers"]["mpc"]["mpc"]["horizon"] == 20
    assert hybrid["env"] == plain["env"]
    assert config_hash(hybrid) != config_hash(plain)
