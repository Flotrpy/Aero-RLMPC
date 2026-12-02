from __future__ import annotations

import dataclasses
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from stable_baselines3 import PPO
from torch import nn

from aero_rlmpc.evaluation.manifest import read_manifest
from aero_rlmpc.training import train as train_module
from aero_rlmpc.training.checkpoints import list_checkpoints, load_checkpoint_state
from aero_rlmpc.training.config import PPOTrainingConfig, ppo_config_to_mapping
from aero_rlmpc.training.envs import make_training_vec_env
from aero_rlmpc.training.train import (
    build_model,
    load_run_config,
    policy_kwargs,
    resolved_config,
    train_ppo,
)
from aero_rlmpc.utils import ConfigError, config_hash


def read_curve_steps(run_dir: Path) -> list[int]:
    lines = (run_dir / "learning_curve.csv").read_text(encoding="utf-8").splitlines()
    return [int(line.split(",")[0]) for line in lines[1:]]


def final_parameters(run_dir: Path) -> dict[str, torch.Tensor]:
    model = PPO.load(run_dir / "final" / "model.zip", device="cpu")
    return model.policy.state_dict()


def interrupt_after(monkeypatch: pytest.MonkeyPatch, steps: int, error: BaseException) -> None:
    original = PPO.learn

    def partial(self: PPO, total_timesteps: int, **kwargs: Any) -> Any:
        original(self, total_timesteps=steps, **kwargs)
        raise error

    monkeypatch.setattr(PPO, "learn", partial)


def test_fresh_run_writes_all_artifacts(tiny_config: PPOTrainingConfig, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    result = train_ppo(tiny_config, 0, run_dir)
    assert result.run_dir == run_dir
    assert result.steps_completed == 64
    assert result.resumed_from is None
    assert result.final.model_path.is_file()
    assert result.final.normalization_path.is_file()
    assert (run_dir / "config.yaml").is_file()
    assert read_curve_steps(run_dir) == [0, 32, 64]
    assert [item.step for item in list_checkpoints(run_dir)] == [32, 64]
    manifest = read_manifest(run_dir)
    assert manifest == result.manifest
    assert manifest.status == "completed"
    assert manifest.steps_completed == 64
    assert manifest.controller == "ppo"
    assert manifest.training_seed == 0
    assert manifest.device == "cpu"
    assert manifest.resumes == 0
    assert manifest.ended_utc is not None
    assert manifest.checkpoints == (
        "checkpoints/step_000000000032",
        "checkpoints/step_000000000064",
    )
    assert manifest.config_hash == config_hash(resolved_config(tiny_config))
    assert manifest.details["validation_seed_split"] == "validation"
    assert manifest.details["seed_splits"]["validation"] == [50_000, 50_049]
    assert manifest.details["training_episode_seed_offset"] == 10**9
    assert load_run_config(run_dir) == tiny_config


def test_training_restores_global_torch_state(
    tiny_config: PPOTrainingConfig, tmp_path: Path
) -> None:
    threads = torch.get_num_threads()
    train_ppo(dataclasses.replace(tiny_config, torch_threads=1), 0, tmp_path / "run")
    assert torch.get_num_threads() == threads
    assert not torch.are_deterministic_algorithms_enabled()


def test_resume_continues_the_step_counter_and_restores_statistics(
    tiny_config: PPOTrainingConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = dataclasses.replace(tiny_config, total_timesteps=96)
    run_dir = tmp_path / "run"
    with monkeypatch.context() as patch:
        interrupt_after(patch, 32, KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            train_ppo(config, 0, run_dir)
    interrupted = read_manifest(run_dir)
    assert interrupted.status == "interrupted"
    assert interrupted.steps_completed == 32
    with open(list_checkpoints(run_dir)[0].normalization_path, "rb") as handle:
        stored = pickle.load(handle)
    restored = make_training_vec_env(
        config, 0, normalization_path=list_checkpoints(run_dir)[0].normalization_path
    )
    np.testing.assert_array_equal(restored.obs_rms.mean, stored.obs_rms.mean)
    np.testing.assert_array_equal(restored.obs_rms.var, stored.obs_rms.var)
    assert restored.obs_rms.count == stored.obs_rms.count
    assert restored.training
    restored.close()
    seen: list[dict[str, Any]] = []
    original = train_module.restore_rng_state
    monkeypatch.setattr(
        train_module, "restore_rng_state", lambda state: (seen.append(state), original(state))
    )
    result = train_ppo(config, 0, run_dir, resume=True)
    assert seen == [load_checkpoint_state(list_checkpoints(run_dir)[0])["rng"]]
    assert result.resumed_from == 32
    assert result.steps_completed == 96
    manifest = read_manifest(run_dir)
    assert manifest.status == "completed"
    assert manifest.resumes == 1
    assert manifest.steps_completed == 96
    assert manifest.checkpoints == tuple(f"checkpoints/step_{n:012d}" for n in (32, 64, 96))
    assert read_curve_steps(run_dir) == [0, 32, 64, 96]
    with open(result.final.normalization_path, "rb") as handle:
        final = pickle.load(handle)
    assert final.obs_rms.count >= stored.obs_rms.count + 64
    assert PPO.load(result.final.model_path, device="cpu").num_timesteps == 96


def test_resume_of_a_finished_run_changes_nothing(
    tiny_config: PPOTrainingConfig, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    train_ppo(tiny_config, 0, run_dir)
    result = train_ppo(tiny_config, 0, run_dir, resume=True)
    assert result.steps_completed == 64
    assert result.resumed_from == 64
    assert read_manifest(run_dir).resumes == 1


def test_same_seed_reproduces_the_policy_and_other_seeds_differ(
    tiny_config: PPOTrainingConfig, tmp_path: Path
) -> None:
    for name, seed in (("a", 7), ("b", 7), ("c", 8)):
        train_ppo(tiny_config, seed, tmp_path / name)
    first, second, other = (final_parameters(tmp_path / name) for name in "abc")
    assert first.keys() == second.keys()
    for key in first:
        assert torch.equal(first[key], second[key]), key
    assert any(not torch.equal(first[key], other[key]) for key in first)


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
def test_failures_mark_the_run_interrupted_and_reraise(
    tiny_config: PPOTrainingConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    interrupt_after(monkeypatch, 32, error)
    with pytest.raises(type(error)):
        train_ppo(tiny_config, 0, tmp_path / "run")
    manifest = read_manifest(tmp_path / "run")
    assert manifest.status == "interrupted"
    assert manifest.steps_completed == 32
    assert manifest.ended_utc is not None
    assert not torch.are_deterministic_algorithms_enabled()


def test_existing_runs_are_not_overwritten(tiny_config: PPOTrainingConfig, tmp_path: Path) -> None:
    train_ppo(tiny_config, 0, tmp_path / "run")
    with pytest.raises(FileExistsError, match="resume it"):
        train_ppo(tiny_config, 0, tmp_path / "run")


def test_resume_requires_an_existing_matching_run(
    tiny_config: PPOTrainingConfig, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    with pytest.raises(ConfigError, match="not found"):
        train_ppo(tiny_config, 0, run_dir, resume=True)
    train_ppo(tiny_config, 0, run_dir)
    with pytest.raises(ConfigError, match="seed 0, not 1"):
        train_ppo(tiny_config, 1, run_dir, resume=True)
    with pytest.raises(ConfigError, match="configuration changed"):
        train_ppo(dataclasses.replace(tiny_config, gamma=0.5), 0, run_dir, resume=True)
    with pytest.raises(ConfigError, match="not 'hybrid'"):
        train_ppo(tiny_config, 0, run_dir, resume=True, controller="hybrid")


def test_resume_requires_a_checkpoint(tiny_config: PPOTrainingConfig, tmp_path: Path) -> None:
    config = dataclasses.replace(tiny_config, checkpoint_freq=1000)
    train_ppo(config, 0, tmp_path / "run")
    with pytest.raises(ConfigError, match="no checkpoint"):
        train_ppo(config, 0, tmp_path / "run", resume=True)


def test_invalid_seeds_are_rejected(tiny_config: PPOTrainingConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed"):
        train_ppo(tiny_config, -1, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_training_without_observation_normalization(
    tiny_config: PPOTrainingConfig, tmp_path: Path
) -> None:
    config = dataclasses.replace(tiny_config, norm_obs=False)
    result = train_ppo(config, 0, tmp_path / "run")
    assert result.steps_completed == 64
    with open(result.final.normalization_path, "rb") as handle:
        assert not pickle.load(handle).norm_obs


def test_training_with_several_environments(tiny_config: PPOTrainingConfig, tmp_path: Path) -> None:
    config = dataclasses.replace(tiny_config, n_envs=2, n_steps=16, batch_size=16)
    result = train_ppo(config, 0, tmp_path / "run")
    assert result.steps_completed == 64


def test_default_policy_has_separate_two_layer_tanh_networks(tmp_path: Path) -> None:
    config = PPOTrainingConfig()
    env = make_training_vec_env(config, 0)
    model = build_model(config, env, 0)
    extractor = model.policy.mlp_extractor
    for network in (extractor.policy_net, extractor.value_net):
        layers = [layer for layer in network if isinstance(layer, nn.Linear)]
        assert [(layer.in_features, layer.out_features) for layer in layers] == [(7, 64), (64, 64)]
        assert [type(layer) for layer in network if not isinstance(layer, nn.Linear)] == [
            nn.Tanh,
            nn.Tanh,
        ]
    assert extractor.policy_net is not extractor.value_net
    assert torch.equal(model.policy.log_std, torch.zeros(2))
    assert (model.learning_rate, model.n_steps, model.batch_size) == (3e-4, 2048, 64)
    assert (model.gamma, model.gae_lambda, model.n_epochs) == (0.99, 0.95, 10)
    env.close()


def test_policy_options_follow_the_config() -> None:
    config = PPOTrainingConfig(
        net_arch_pi=(16,), net_arch_vf=(8, 8), activation="relu", log_std_init=-1.0
    )
    kwargs = policy_kwargs(config)
    assert kwargs["net_arch"] == {"pi": [16], "vf": [8, 8]}
    assert kwargs["activation_fn"] is nn.ReLU
    assert kwargs["log_std_init"] == -1.0
    env = make_training_vec_env(config, 0)
    model = build_model(config, env, 0)
    assert torch.equal(model.policy.log_std, torch.full((2,), -1.0))
    assert len(model.policy.mlp_extractor.value_net) == 4
    env.close()


def test_resolved_config_covers_the_ppo_and_environment_files(
    tiny_config: PPOTrainingConfig, repo_root: Path, tmp_path: Path
) -> None:
    resolved = resolved_config(tiny_config)
    assert resolved["ppo"] == ppo_config_to_mapping(tiny_config)
    assert set(resolved["env"]) == {
        "default",
        "atmosphere",
        "vehicle",
        "wind",
        "vehicle_randomization",
        "splits",
    }
    configs = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", configs)
    assert resolved_config(tiny_config, configs) == resolved
    edited = configs / "env" / "default.yaml"
    document = yaml.safe_load(edited.read_text(encoding="utf-8"))
    document["env"]["reward"]["success_bonus"] = 11.0
    edited.write_text(yaml.safe_dump(document), encoding="utf-8")
    assert config_hash(resolved_config(tiny_config, configs)) != config_hash(resolved)


def test_run_with_an_explicit_config_directory(
    tiny_config: PPOTrainingConfig, repo_root: Path, tmp_path: Path
) -> None:
    configs = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", configs)
    result = train_ppo(tiny_config, 0, tmp_path / "run", config_dir=configs)
    assert result.manifest.config_dir == str(configs)
