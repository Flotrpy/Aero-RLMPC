from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from aero_rlmpc.controllers import (
    RESIDUAL_OBSERVATION_DIM,
    Controller,
    MPCController,
    ResidualConfig,
    load_mpc_controller,
)
from aero_rlmpc.controllers.hybrid import HybridController
from aero_rlmpc.controllers.ppo import ObservationNormalizer, load_normalizer
from aero_rlmpc.envs import ResidualActionWrapper, make_env
from aero_rlmpc.evaluation.rollout import run_episode
from aero_rlmpc.training import (
    HybridTrainingConfig,
    PPOTrainingConfig,
    build_hybrid_model,
    build_model,
    train_hybrid,
)
from aero_rlmpc.utils import ConfigError

SEED = 50_000
DIAGNOSTIC_KEYS = {
    "solve_time",
    "status",
    "fallback",
    "fallback_used",
    "objective",
    "predicted_next_state",
    "tilt_slack",
    "altitude_slack",
    "u_base",
    "residual",
    "scaled_residual",
    "u_raw",
    "clip_active",
    "non_finite_output",
    "policy_action",
    "residual_observation",
    "normalized_observation",
}


@pytest.fixture(scope="module")
def run_dir(fast_configs: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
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
        ResidualConfig(rho_beta=0.3),
    )
    path = tmp_path_factory.mktemp("hybrid_runs") / "run"
    train_hybrid(config, 0, path, config_dir=fast_configs)
    return path


def sample_observation(fast_configs: Path, seed: int = 1) -> np.ndarray:
    return make_env("calm_nominal", fast_configs).reset(options={"episode_seed": seed})[0]


def zero_policy(fast_configs: Path) -> PPO:
    config = HybridTrainingConfig(PPOTrainingConfig(), ResidualConfig())
    venv = DummyVecEnv(
        [
            lambda: ResidualActionWrapper(
                make_env("calm_nominal", fast_configs), load_mpc(fast_configs)
            )
        ]
    )
    model = build_hybrid_model(config, VecNormalize(venv), 0)
    venv.close()
    return model


def load_mpc(fast_configs: Path) -> MPCController:
    return load_mpc_controller(fast_configs)


def test_controller_acts_inside_the_box_and_is_deterministic(
    run_dir: Path, fast_configs: Path
) -> None:
    controller = HybridController.from_run_dir(run_dir, config_dir=fast_configs)
    assert isinstance(controller, Controller)
    observation = sample_observation(fast_configs)
    controller.reset(SEED)
    action, info = controller.act(observation)
    assert action.shape == (2,)
    assert 0.0 <= action[0] <= 1.0
    assert -1.0 <= action[1] <= 1.0
    controller.reset(SEED)
    again, other = controller.act(observation)
    np.testing.assert_array_equal(action, again)
    np.testing.assert_array_equal(info["policy_action"], other["policy_action"])
    fresh = HybridController.from_run_dir(run_dir, config_dir=fast_configs)
    fresh.reset(SEED)
    np.testing.assert_array_equal(fresh.act(observation)[0], action)


def test_diagnostics_report_the_whole_c4_sequence(run_dir: Path, fast_configs: Path) -> None:
    controller = HybridController.from_run_dir(run_dir, config_dir=fast_configs)
    controller.reset(SEED)
    action, info = controller.act(sample_observation(fast_configs))
    assert set(info) == DIAGNOSTIC_KEYS
    np.testing.assert_allclose(action, info["u_base"] + info["scaled_residual"], atol=1e-12)
    assert np.all(np.abs(info["scaled_residual"]) <= controller.config.beta)
    assert info["residual_observation"].shape == (RESIDUAL_OBSERVATION_DIM,)
    np.testing.assert_array_equal(info["residual_observation"][7:9], info["u_base"])
    np.testing.assert_array_equal(info["residual_observation"][9:15], info["predicted_next_state"])
    assert info["residual_observation"][15] == float(info["fallback_used"])
    assert info["fallback"] == "none"
    assert info["solve_time"] > 0.0
    assert isinstance(info["clip_active"], bool)
    assert info["non_finite_output"] is False
    assert np.all(np.abs(info["policy_action"]) <= 1.0 + 1e-6)


def test_observations_use_the_frozen_training_statistics(run_dir: Path, fast_configs: Path) -> None:
    controller = HybridController.from_run_dir(run_dir, config_dir=fast_configs)
    normalizer = load_normalizer(run_dir / "final" / "vecnormalize.pkl")
    assert isinstance(normalizer, ObservationNormalizer)
    assert controller.normalizer is not None
    controller.reset(SEED)
    _, info = controller.act(sample_observation(fast_configs, 2))
    np.testing.assert_array_equal(
        info["normalized_observation"], normalizer.normalize(info["residual_observation"])
    )
    assert info["normalized_observation"].shape == (RESIDUAL_OBSERVATION_DIM,)


def test_residual_scale_comes_from_the_run(run_dir: Path, fast_configs: Path) -> None:
    controller = HybridController.from_run_dir(run_dir, config_dir=fast_configs)
    assert controller.config == ResidualConfig(rho_beta=0.3)
    assert isinstance(controller.mpc, MPCController)
    rng = np.random.default_rng(0)
    controller.reset(SEED)
    base = sample_observation(fast_configs)
    for _ in range(5):
        noisy = base + rng.normal(0.0, 0.05, size=7)
        noisy[6] = 0.5
        action, info = controller.act(noisy)
        assert np.all(np.abs(action - info["u_base"]) <= ResidualConfig(rho_beta=0.3).beta + 1e-12)


def test_latest_checkpoint_source_and_run_through_the_environment(
    run_dir: Path, fast_configs: Path
) -> None:
    controller = HybridController.from_run_dir(run_dir, source="latest", config_dir=fast_configs)
    result = run_episode(make_env("calm_nominal", fast_configs), controller, SEED)
    assert result.steps == 40
    assert result.outcome == "timeout"


def test_applied_action_is_fed_back_to_the_mpc(run_dir: Path, fast_configs: Path) -> None:
    controller = HybridController.from_run_dir(run_dir, config_dir=fast_configs)
    controller.reset(SEED)
    action, _ = controller.act(sample_observation(fast_configs))
    np.testing.assert_array_equal(controller.mpc.previous_action, action)


def test_reset_restarts_the_mpc_and_validates_the_seed(run_dir: Path, fast_configs: Path) -> None:
    controller = HybridController.from_run_dir(run_dir, config_dir=fast_configs)
    observation = sample_observation(fast_configs)
    controller.reset(SEED)
    first, _ = controller.act(observation)
    controller.act(observation)
    controller.reset(SEED)
    assert controller.mpc.plan_length == 0
    np.testing.assert_array_equal(controller.act(observation)[0], first)
    controller.reset()
    with pytest.raises(ValueError, match="seed"):
        controller.reset(-1)


def test_malformed_observations_are_rejected(run_dir: Path, fast_configs: Path) -> None:
    controller = HybridController.from_run_dir(run_dir, config_dir=fast_configs)
    with pytest.raises(ValueError, match="observation"):
        controller.act(np.zeros(6))


def test_zero_initialized_policy_reproduces_the_mpc_controller(fast_configs: Path) -> None:
    hybrid = HybridController(
        zero_policy(fast_configs), None, load_mpc(fast_configs), ResidualConfig()
    )
    reference = load_mpc(fast_configs)
    hybrid_env, reference_env = (
        make_env("calm_nominal", fast_configs),
        make_env("calm_nominal", fast_configs),
    )
    observation, _ = hybrid_env.reset(options={"episode_seed": SEED})
    plain, _ = reference_env.reset(options={"episode_seed": SEED})
    hybrid.reset(SEED)
    reference.reset(SEED)
    for _ in range(15):
        action, info = hybrid.act(observation)
        expected, _ = reference.act(plain)
        np.testing.assert_allclose(action, expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(info["scaled_residual"], [0.0, 0.0])
        observation, *_ = hybrid_env.step(action)
        plain, *_ = reference_env.step(expected)


def test_constructor_validates_its_arguments(fast_configs: Path) -> None:
    model = zero_policy(fast_configs)
    mpc = load_mpc(fast_configs)
    with pytest.raises(TypeError, match="PPO"):
        HybridController("model", None, mpc, ResidualConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ObservationNormalizer"):
        HybridController(model, object(), mpc, ResidualConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MPCController"):
        HybridController(model, None, object(), ResidualConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ResidualConfig"):
        HybridController(model, None, mpc, 0.2)  # type: ignore[arg-type]


def test_models_must_use_the_residual_interface(fast_configs: Path) -> None:
    mpc = load_mpc(fast_configs)
    plain_env = VecNormalize(DummyVecEnv([lambda: make_env("calm_nominal", fast_configs)]))
    plain = build_model(PPOTrainingConfig(), plain_env, 0)
    with pytest.raises(ValueError, match="16-D"):
        HybridController(plain, None, mpc, ResidualConfig())
    residual_env = VecNormalize(
        DummyVecEnv([lambda: ResidualActionWrapper(make_env("calm_nominal", fast_configs), mpc)])
    )
    narrow = build_model(PPOTrainingConfig(), residual_env, 0)
    narrow.action_space = type(narrow.action_space)(-1.0, 1.0, shape=(3,))
    with pytest.raises(ValueError, match="2-D"):
        HybridController(narrow, None, mpc, ResidualConfig())


def test_loading_reports_bad_sources_and_missing_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source"):
        HybridController.from_run_dir(tmp_path, source="best")
    with pytest.raises(ConfigError, match="no checkpoint"):
        HybridController.from_run_dir(tmp_path, source="latest")
