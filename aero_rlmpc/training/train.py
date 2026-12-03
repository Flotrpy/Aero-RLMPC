from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import VecEnv
from torch import nn

from aero_rlmpc.controllers.residual import ResidualConfig, residual_config_to_mapping
from aero_rlmpc.envs import default_config_dir
from aero_rlmpc.evaluation.manifest import (
    STATUS_COMPLETED,
    STATUS_INTERRUPTED,
    STATUS_RUNNING,
    RunManifest,
    finish,
    manifest_path,
    new_manifest,
    read_manifest,
    update_manifest,
    write_manifest,
)
from aero_rlmpc.training.callbacks import RunCheckpointCallback, ValidationCallback
from aero_rlmpc.training.checkpoints import (
    CONFIG_FILE,
    Checkpoint,
    latest_checkpoint,
    load_checkpoint_state,
    restore_rng_state,
    save_final,
)
from aero_rlmpc.training.config import (
    PPOTrainingConfig,
    load_ppo_config,
    ppo_config_to_mapping,
)
from aero_rlmpc.training.envs import (
    TRAINING_SEED_OFFSET,
    TRAINING_SEED_SPAN,
    VALIDATION_SEED_SPLIT,
    make_training_vec_env,
    make_validation_vec_env,
    validation_seeds,
)
from aero_rlmpc.training.hybrid_config import (
    HybridTrainingConfig,
    hybrid_config_to_mapping,
    load_hybrid_config,
)
from aero_rlmpc.utils import ConfigError, config_hash, load_seed_splits, load_yaml, validate_seed
from aero_rlmpc.utils.seeding import seed_everything

CONTROLLER_PPO = "ppo"
CONTROLLER_HYBRID = "hybrid"
ACTIVATION_FUNCTIONS: Mapping[str, type[nn.Module]] = {"tanh": nn.Tanh, "relu": nn.ReLU}

_ENV_CONFIG_FILES = (
    "default",
    "atmosphere",
    "vehicle",
    "wind",
    "vehicle_randomization",
    "splits",
)
_CONTROLLER_CONFIG_FILES = ("mpc", "baseline")
_CONFIG_HEADER = "# Resolved training configuration written by scripts/train.py.\n"


@dataclass(frozen=True)
class TrainingResult:
    run_dir: Path
    steps_completed: int
    final: Checkpoint
    manifest: RunManifest
    resumed_from: int | None


def resolved_config(
    config: PPOTrainingConfig,
    config_dir: str | os.PathLike[str] | None = None,
    residual: ResidualConfig | None = None,
) -> dict[str, Any]:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    resolved: dict[str, Any] = {"ppo": ppo_config_to_mapping(config)}
    if residual is not None:
        resolved["residual"] = residual_config_to_mapping(residual)
        resolved["controllers"] = {
            name: load_yaml(root / "controllers" / f"{name}.yaml")
            for name in _CONTROLLER_CONFIG_FILES
        }
    resolved["env"] = {name: load_yaml(root / "env" / f"{name}.yaml") for name in _ENV_CONFIG_FILES}
    return resolved


def policy_kwargs(config: PPOTrainingConfig) -> dict[str, Any]:
    return {
        "net_arch": {"pi": list(config.net_arch_pi), "vf": list(config.net_arch_vf)},
        "activation_fn": ACTIVATION_FUNCTIONS[config.activation],
        "log_std_init": config.log_std_init,
    }


def build_model(config: PPOTrainingConfig, env: VecEnv, training_seed: int) -> PPO:
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        policy_kwargs=policy_kwargs(config),
        seed=validate_seed(training_seed),
        device=config.device,
        verbose=0,
    )


def zero_residual_head(model: PPO) -> None:
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()


def build_hybrid_model(config: HybridTrainingConfig, env: VecEnv, training_seed: int) -> PPO:
    model = build_model(config.ppo, env, training_seed)
    if config.residual.zero_init:
        zero_residual_head(model)
    return model


def _seed_split_details(config_dir: str | os.PathLike[str] | None) -> dict[str, list[int]]:
    root = default_config_dir() if config_dir is None else Path(config_dir)
    splits = load_seed_splits(root / "env" / "splits.yaml")
    return {name: [pool.start, pool.stop - 1] for name, pool in splits.items()}


def _check_resumable(
    previous: RunManifest, seed: int, resolved_hash: str, controller: str, run_dir: Path
) -> None:
    if previous.controller != controller:
        raise ConfigError(f"{run_dir} holds a {previous.controller!r} run, not {controller!r}")
    if previous.training_seed != seed:
        raise ConfigError(f"{run_dir} was trained with seed {previous.training_seed}, not {seed}")
    if previous.config_hash != resolved_hash:
        raise ConfigError(f"configuration changed since {run_dir} was started; cannot resume")


def train_ppo(
    config: PPOTrainingConfig,
    training_seed: int,
    run_dir: str | os.PathLike[str],
    config_dir: str | os.PathLike[str] | None = None,
    resume: bool = False,
    controller: str = CONTROLLER_PPO,
) -> TrainingResult:
    return _train(config, None, training_seed, run_dir, config_dir, resume, controller)


def train_hybrid(
    config: HybridTrainingConfig,
    training_seed: int,
    run_dir: str | os.PathLike[str],
    config_dir: str | os.PathLike[str] | None = None,
    resume: bool = False,
    controller: str = CONTROLLER_HYBRID,
) -> TrainingResult:
    if not isinstance(config, HybridTrainingConfig):
        raise TypeError(f"config must be a HybridTrainingConfig, got {type(config).__name__}")
    return _train(config.ppo, config, training_seed, run_dir, config_dir, resume, controller)


def _train(
    config: PPOTrainingConfig,
    hybrid: HybridTrainingConfig | None,
    training_seed: int,
    run_dir: str | os.PathLike[str],
    config_dir: str | os.PathLike[str] | None,
    resume: bool,
    controller: str,
) -> TrainingResult:
    seed = validate_seed(training_seed)
    run_path = Path(run_dir)
    residual = None if hybrid is None else hybrid.residual
    resolved = resolved_config(config, config_dir, residual)
    checkpoint: Checkpoint | None = None
    if resume:
        previous = read_manifest(run_path)
        _check_resumable(previous, seed, config_hash(resolved), controller, run_path)
        checkpoint = latest_checkpoint(run_path)
        if checkpoint is None:
            raise ConfigError(f"no checkpoint to resume from in {run_path}")
        manifest = dataclasses.replace(
            previous,
            status=STATUS_RUNNING,
            ended_utc=None,
            ended_local=None,
            steps_completed=checkpoint.step,
            resumes=previous.resumes + 1,
        )
    elif manifest_path(run_path).exists():
        raise FileExistsError(
            f"{run_path} already holds a run; resume it or choose a new directory"
        )
    else:
        manifest = new_manifest(
            controller,
            seed,
            resolved,
            config.total_timesteps,
            config.device,
            config_dir,
            details={
                "train_split": config.train_split,
                "validation_split": config.validation_split,
                "validation_seed_split": VALIDATION_SEED_SPLIT,
                "training_episode_seed_offset": TRAINING_SEED_OFFSET,
                "training_episode_seed_span": TRAINING_SEED_SPAN,
                "seed_splits": _seed_split_details(config_dir),
                **({} if residual is None else {"residual": residual_config_to_mapping(residual)}),
            },
        )
    run_path.mkdir(parents=True, exist_ok=True)
    with open(run_path / CONFIG_FILE, "w", encoding="utf-8", newline="") as handle:
        handle.write(_CONFIG_HEADER)
        document = (
            {"ppo": ppo_config_to_mapping(config)}
            if hybrid is None
            else hybrid_config_to_mapping(hybrid)
        )
        yaml.safe_dump(document, handle, sort_keys=False)
    write_manifest(run_path, manifest)

    deterministic = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    seed_everything(seed, deterministic_torch=True)
    torch.set_num_threads(config.torch_threads)
    train_env = make_training_vec_env(
        config,
        seed,
        config_dir=config_dir,
        segment=manifest.resumes,
        normalization_path=None if checkpoint is None else checkpoint.normalization_path,
        residual=residual,
    )
    validation_env = make_validation_vec_env(config, train_env, config_dir, residual=residual)
    try:
        if checkpoint is None:
            model = (
                build_model(config, train_env, seed)
                if hybrid is None
                else build_hybrid_model(hybrid, train_env, seed)
            )
            remaining = config.total_timesteps
        else:
            model = PPO.load(checkpoint.model_path, env=train_env, device=config.device)
            restore_rng_state(load_checkpoint_state(checkpoint)["rng"])
            remaining = max(config.total_timesteps - int(model.num_timesteps), 0)
        update_manifest(run_path, device=str(model.device))
        callbacks = CallbackList(
            [
                RunCheckpointCallback(run_path, train_env, config.checkpoint_freq),
                ValidationCallback(
                    run_path,
                    validation_env,
                    validation_seeds(config.eval_episodes, config_dir),
                    config.eval_freq,
                ),
            ]
        )
        try:
            model.learn(
                total_timesteps=remaining,
                callback=callbacks,
                reset_num_timesteps=checkpoint is None,
            )
        except BaseException:
            write_manifest(
                run_path,
                finish(read_manifest(run_path), STATUS_INTERRUPTED, int(model.num_timesteps)),
            )
            raise
        final = save_final(model, train_env, run_path)
        manifest = finish(read_manifest(run_path), STATUS_COMPLETED, int(model.num_timesteps))
        write_manifest(run_path, manifest)
    finally:
        train_env.close()
        validation_env.close()
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)
    return TrainingResult(
        run_dir=run_path,
        steps_completed=manifest.steps_completed,
        final=final,
        manifest=manifest,
        resumed_from=None if checkpoint is None else checkpoint.step,
    )


def load_run_config(run_dir: str | os.PathLike[str]) -> PPOTrainingConfig:
    return load_ppo_config(Path(run_dir) / CONFIG_FILE)


def load_hybrid_run_config(run_dir: str | os.PathLike[str]) -> HybridTrainingConfig:
    return load_hybrid_config(Path(run_dir) / CONFIG_FILE)
