from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from aero_rlmpc.controllers import (
    OBSERVATION_DIM,
    REDUCED_RESIDUAL_OBSERVATION_DIM,
    RESIDUAL_OBSERVATION_DIM,
    BaselineGains,
    MPCConfig,
    MPCController,
    ResidualConfig,
    residual_observation,
)
from aero_rlmpc.controllers.hybrid import HybridController
from aero_rlmpc.controllers.residual import (
    residual_config_from_config,
    residual_config_to_mapping,
)
from aero_rlmpc.envs import ResidualActionWrapper, make_env
from aero_rlmpc.training import (
    HybridTrainingConfig,
    PPOTrainingConfig,
    build_hybrid_model,
    hybrid_config_from_config,
    hybrid_config_to_mapping,
    train_hybrid,
)
from aero_rlmpc.utils import ConfigError

SEED = 50_000
OBSERVATION = np.array([0.3, 1.2, 0.05, -0.4, 0.05, 0.0, 0.5])
PREDICTION = np.array([0.31, 1.18, 0.05, -0.39, 0.05, 0.01])
U_BASE = np.array([0.5, 0.1])
REDUCED = ResidualConfig(include_mpc_features=False)


def build_mpc() -> MPCController:
    return MPCController.from_config(
        MPCConfig(horizon=5), make_env("calm_nominal").config, BaselineGains()
    )


def build_wrapper(config: ResidualConfig | None = None) -> ResidualActionWrapper:
    return ResidualActionWrapper(make_env("calm_nominal"), build_mpc(), config)


def policy_for(config: ResidualConfig, tiny_config: PPOTrainingConfig) -> PPO:
    venv = DummyVecEnv([lambda: build_wrapper(config)])
    model = build_hybrid_model(HybridTrainingConfig(tiny_config, config), VecNormalize(venv), 0)
    venv.close()
    return model


def test_defaults_are_unchanged() -> None:
    config = ResidualConfig()
    assert config.include_mpc_features and config.zero_init
    assert config.observation_dim == RESIDUAL_OBSERVATION_DIM == 16
    assert residual_config_to_mapping(config) == {"rho_beta": 0.2, "sigma0": 0.1}
    assert residual_config_from_config({"rho_beta": 0.2, "sigma0": 0.1}) == config


def test_reduced_dimension_is_the_observation_plus_the_fallback_flag() -> None:
    assert REDUCED_RESIDUAL_OBSERVATION_DIM == OBSERVATION_DIM + 1 == 8
    assert REDUCED.observation_dim == REDUCED_RESIDUAL_OBSERVATION_DIM


@pytest.mark.parametrize("name", ["include_mpc_features", "zero_init"])
@pytest.mark.parametrize("value", [1, "yes", None])
def test_flags_must_be_booleans(name: str, value: Any) -> None:
    with pytest.raises(TypeError, match=name):
        ResidualConfig(**{name: value})


def test_non_default_flags_round_trip_through_the_mapping() -> None:
    config = ResidualConfig(rho_beta=0.1, include_mpc_features=False, zero_init=False)
    mapping = residual_config_to_mapping(config)
    assert mapping == {
        "rho_beta": 0.1,
        "sigma0": 0.1,
        "include_mpc_features": False,
        "zero_init": False,
    }
    assert residual_config_from_config(mapping) == config
    only_one = residual_config_to_mapping(ResidualConfig(zero_init=False))
    assert only_one == {"rho_beta": 0.2, "sigma0": 0.1, "zero_init": False}


def test_loader_accepts_explicit_defaults_and_rejects_bad_flags() -> None:
    explicit = {"rho_beta": 0.2, "sigma0": 0.1, "include_mpc_features": True, "zero_init": True}
    assert residual_config_from_config(explicit) == ResidualConfig()
    with pytest.raises(ConfigError, match="boolean"):
        residual_config_from_config({"rho_beta": 0.2, "sigma0": 0.1, "zero_init": "no"})
    with pytest.raises(ConfigError, match="unknown keys"):
        residual_config_from_config({"rho_beta": 0.2, "sigma0": 0.1, "extra": True})


def test_hybrid_config_round_trips_the_flags(tiny_config: PPOTrainingConfig) -> None:
    config = HybridTrainingConfig(tiny_config, ResidualConfig(zero_init=False))
    rebuilt = hybrid_config_from_config(hybrid_config_to_mapping(config))
    assert rebuilt == config
    assert not rebuilt.residual.zero_init


def test_reduced_observation_drops_the_mpc_features() -> None:
    features = residual_observation(OBSERVATION, U_BASE, PREDICTION, True, False)
    assert features.shape == (REDUCED_RESIDUAL_OBSERVATION_DIM,)
    np.testing.assert_array_equal(features[:7], OBSERVATION)
    assert features[7] == 1.0
    full = residual_observation(OBSERVATION, U_BASE, PREDICTION, True)
    np.testing.assert_array_equal(
        full, residual_observation(OBSERVATION, U_BASE, PREDICTION, True, True)
    )
    np.testing.assert_array_equal(full[:7], features[:7])
    assert full[-1] == features[-1]
    with pytest.raises(ValueError, match="u_base"):
        residual_observation(OBSERVATION, [0.5], PREDICTION, False, False)


def test_default_wrapper_observation_is_unchanged() -> None:
    explicit = build_wrapper(ResidualConfig(include_mpc_features=True, zero_init=True))
    default = build_wrapper()
    first, _ = default.reset(options={"episode_seed": SEED})
    second, _ = explicit.reset(options={"episode_seed": SEED})
    np.testing.assert_array_equal(first, second)
    assert default.observation_space.shape == (RESIDUAL_OBSERVATION_DIM,)
    for _ in range(3):
        action = np.array([0.3, -0.2])
        np.testing.assert_array_equal(default.step(action)[0], explicit.step(action)[0])


def test_reduced_wrapper_observes_the_plain_observation_and_the_flag() -> None:
    wrapper = build_wrapper(REDUCED)
    assert wrapper.observation_space.shape == (REDUCED_RESIDUAL_OBSERVATION_DIM,)
    features, info = wrapper.reset(options={"episode_seed": SEED})
    plain, _ = make_env("calm_nominal").reset(options={"episode_seed": SEED})
    np.testing.assert_array_equal(features[:7], plain)
    assert features[7] == float(info["fallback"])
    nxt, *_ = wrapper.step(np.zeros(2))
    assert nxt.shape == (REDUCED_RESIDUAL_OBSERVATION_DIM,)
    assert wrapper.observation_space.contains(nxt)


def test_reduced_wrapper_still_applies_the_residual_to_the_mpc_action() -> None:
    reduced, full = build_wrapper(REDUCED), build_wrapper()
    for wrapper in (reduced, full):
        wrapper.reset(options={"episode_seed": SEED})
    action = np.array([0.5, -0.5])
    *_, reduced_info = reduced.step(action)
    *_, full_info = full.step(action)
    np.testing.assert_array_equal(reduced_info["action_applied"], full_info["action_applied"])
    np.testing.assert_array_equal(reduced_info["u_base"], full_info["u_base"])


def test_zero_init_option_controls_the_policy_head(tiny_config: PPOTrainingConfig) -> None:
    zero = policy_for(ResidualConfig(), tiny_config)
    assert torch.count_nonzero(zero.policy.action_net.weight) == 0
    default = policy_for(ResidualConfig(zero_init=False), tiny_config)
    assert torch.count_nonzero(default.policy.action_net.weight) > 0
    torch.testing.assert_close(default.policy.log_std.detach(), torch.full((2,), math.log(0.1)))
    assert default.observation_space.shape == (RESIDUAL_OBSERVATION_DIM,)
    action, _ = default.predict(np.ones((1, RESIDUAL_OBSERVATION_DIM)), deterministic=True)
    assert np.any(action != 0.0)


def test_reduced_policy_observes_eight_inputs(tiny_config: PPOTrainingConfig) -> None:
    model = policy_for(REDUCED, tiny_config)
    assert model.observation_space.shape == (REDUCED_RESIDUAL_OBSERVATION_DIM,)
    assert model.policy.action_net.weight.shape == (2, 8)
    assert torch.count_nonzero(model.policy.action_net.weight) == 0


@pytest.fixture(scope="module")
def reduced_run(fast_configs: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    config = HybridTrainingConfig(
        PPOTrainingConfig(
            n_steps=32,
            batch_size=16,
            n_epochs=1,
            net_arch_pi=(8,),
            net_arch_vf=(8,),
            total_timesteps=64,
            checkpoint_freq=32,
            eval_freq=64,
            eval_episodes=1,
            train_split="calm_nominal",
            validation_split="calm_nominal",
        ),
        ResidualConfig(include_mpc_features=False, zero_init=False),
    )
    path = tmp_path_factory.mktemp("reduced_runs") / "run"
    train_hybrid(config, 0, path, config_dir=fast_configs)
    return path


def test_reduced_run_loads_into_a_controller_that_matches_its_policy(
    reduced_run: Path, fast_configs: Path
) -> None:
    controller = HybridController.from_run_dir(reduced_run, config_dir=fast_configs)
    assert not controller.config.include_mpc_features
    assert not controller.config.zero_init
    observation = make_env("calm_nominal", fast_configs).reset(options={"episode_seed": SEED})[0]
    controller.reset(SEED)
    action, info = controller.act(observation)
    assert info["residual_observation"].shape == (REDUCED_RESIDUAL_OBSERVATION_DIM,)
    np.testing.assert_array_equal(info["residual_observation"][:7], observation)
    assert 0.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0


def test_controller_rejects_a_policy_with_the_wrong_observation_size(
    tiny_config: PPOTrainingConfig,
) -> None:
    model = policy_for(ResidualConfig(), tiny_config)
    mpc = build_mpc()
    with pytest.raises(ValueError, match="8-D residual observation"):
        HybridController(model, None, mpc, REDUCED)
    reduced_model = policy_for(REDUCED, tiny_config)
    with pytest.raises(ValueError, match="16-D residual observation"):
        HybridController(reduced_model, None, mpc, ResidualConfig())
