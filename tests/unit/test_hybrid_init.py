from __future__ import annotations

import math

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from aero_rlmpc.controllers import BaselineGains, MPCConfig, MPCController
from aero_rlmpc.envs import ResidualActionWrapper, make_env
from aero_rlmpc.training import (
    HybridTrainingConfig,
    PPOTrainingConfig,
    build_hybrid_model,
    build_model,
    zero_residual_head,
)

SEED = 50_000


def build_mpc() -> MPCController:
    return MPCController.from_config(
        MPCConfig(horizon=5), make_env("calm_nominal").config, BaselineGains()
    )


def residual_vec_env(config: PPOTrainingConfig) -> VecNormalize:
    venv = DummyVecEnv([lambda: ResidualActionWrapper(make_env("calm_nominal"), build_mpc())])
    return VecNormalize(venv, norm_obs=config.norm_obs, norm_reward=False)


def test_policy_mean_head_starts_at_exactly_zero(tiny_hybrid_config: HybridTrainingConfig) -> None:
    env = residual_vec_env(tiny_hybrid_config.ppo)
    model = build_hybrid_model(tiny_hybrid_config, env, 0)
    head = model.policy.action_net
    assert torch.count_nonzero(head.weight) == 0
    assert torch.count_nonzero(head.bias) == 0
    assert head.weight.shape == (2, 8)
    for network in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
        assert torch.count_nonzero(network[0].weight) > 0
    assert torch.count_nonzero(model.policy.value_net.weight) > 0
    assert torch.count_nonzero(model.policy.value_net.bias) == 0
    env.close()


def test_initial_log_std_follows_sigma0(tiny_hybrid_config: HybridTrainingConfig) -> None:
    env = residual_vec_env(tiny_hybrid_config.ppo)
    model = build_hybrid_model(tiny_hybrid_config, env, 0)
    expected = torch.full((2,), math.log(0.1))
    torch.testing.assert_close(model.policy.log_std.detach(), expected)
    observation = torch.zeros((1, 16))
    distribution = model.policy.get_distribution(observation).distribution
    torch.testing.assert_close(distribution.stddev, torch.full((1, 2), 0.1))
    assert torch.count_nonzero(distribution.mean) == 0
    sampled, _ = model.predict(np.zeros((1, 16)), deterministic=False)
    assert np.any(sampled != 0.0)
    assert np.all(np.abs(sampled) < 1.0)
    env.close()


def test_zero_residual_head_only_touches_the_mean_layer(
    tiny_hybrid_config: HybridTrainingConfig,
) -> None:
    env = residual_vec_env(tiny_hybrid_config.ppo)
    model = build_model(tiny_hybrid_config.ppo, env, 3)
    before = {name: value.clone() for name, value in model.policy.state_dict().items()}
    zero_residual_head(model)
    for name, value in model.policy.state_dict().items():
        if name.startswith("action_net"):
            assert torch.count_nonzero(value) == 0
        else:
            assert torch.equal(value, before[name]), name
    assert torch.count_nonzero(before["action_net.weight"]) > 0
    env.close()


def test_deterministic_initial_action_is_zero_and_the_hybrid_equals_the_mpc(
    tiny_hybrid_config: HybridTrainingConfig,
) -> None:
    env = residual_vec_env(tiny_hybrid_config.ppo)
    model = build_hybrid_model(tiny_hybrid_config, env, 0)
    env.set_options({"episode_seed": SEED})
    observation = env.reset()
    reference_env, reference_mpc = make_env("calm_nominal"), build_mpc()
    plain, _ = reference_env.reset(options={"episode_seed": SEED})
    reference_mpc.reset(SEED)
    for _ in range(10):
        action, _ = model.predict(observation, deterministic=True)
        assert np.all(action == 0.0)
        observation, _, dones, infos = env.step(action)
        expected, _ = reference_mpc.act(plain)
        plain, _, terminated, truncated, reference_info = reference_env.step(expected)
        np.testing.assert_allclose(
            infos[0]["action_applied"], reference_info["action_applied"], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(infos[0]["u_base"], expected)
        assert not (dones[0] or terminated or truncated)
    env.close()


def test_training_moves_the_zero_initialized_head(tiny_hybrid_config: HybridTrainingConfig) -> None:
    env = residual_vec_env(tiny_hybrid_config.ppo)
    model = build_hybrid_model(tiny_hybrid_config, env, 0)
    model.learn(total_timesteps=64)
    assert torch.count_nonzero(model.policy.action_net.weight) > 0
    env.close()
