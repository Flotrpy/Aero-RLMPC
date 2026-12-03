from __future__ import annotations

import pytest
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from aero_rlmpc.controllers import ResidualConfig, load_mpc_controller
from aero_rlmpc.controllers.hybrid import HybridController
from aero_rlmpc.envs import ResidualActionWrapper, make_env
from aero_rlmpc.evaluation.rollout import run_episode
from aero_rlmpc.training import HybridTrainingConfig, PPOTrainingConfig, build_hybrid_model

pytestmark = pytest.mark.slow


def test_zero_initialized_hybrid_lands_exactly_like_the_mpc_controller() -> None:
    residual = ResidualConfig()
    venv = DummyVecEnv(
        [lambda: ResidualActionWrapper(make_env("calm_nominal"), load_mpc_controller(), residual)]
    )
    model = build_hybrid_model(
        HybridTrainingConfig(PPOTrainingConfig(), residual), VecNormalize(venv), 0
    )
    venv.close()
    hybrid = HybridController(model, None, load_mpc_controller(), residual)
    mpc = load_mpc_controller()
    env = make_env("calm_nominal")
    for seed in (50_000, 50_001):
        expected = run_episode(env, mpc, seed)
        actual = run_episode(env, hybrid, seed)
        assert actual.outcome == expected.outcome == "success"
        assert actual.steps == expected.steps
        assert actual.total_reward == pytest.approx(expected.total_reward, rel=0, abs=1e-9)
        assert actual.terminal_state == pytest.approx(expected.terminal_state, rel=0, abs=1e-9)
