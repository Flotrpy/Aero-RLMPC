from __future__ import annotations

import numpy as np
import pytest

from aero_rlmpc.controllers import MPCController, load_mpc_controller
from aero_rlmpc.controllers.mpc import FALLBACK_NONE
from aero_rlmpc.envs import DescentEnv, make_env
from aero_rlmpc.evaluation import run_episodes

SLOW_SEEDS = range(50000, 50010)


@pytest.fixture(scope="module")
def controller() -> MPCController:
    return load_mpc_controller()


def test_frozen_weights_land_in_a_calm_nominal_validation_episode(
    controller: MPCController,
) -> None:
    env: DescentEnv = make_env("calm_nominal")
    observation, _ = env.reset(options={"episode_seed": 50000})
    controller.reset(50000)
    done = False
    while not done:
        action, info = controller.act(observation)
        assert info["fallback"] == FALLBACK_NONE
        assert np.all(action >= [0.0, -1.0]) and np.all(action <= [1.0, 1.0])
        observation, _, terminated, truncated, step_info = env.step(action)
        assert not step_info["soft_constraint_violation"]
        done = terminated or truncated
    assert step_info["outcome"] == "success"


@pytest.mark.slow
def test_frozen_weights_land_reliably_on_more_validation_seeds(controller: MPCController) -> None:
    env: DescentEnv = make_env("calm_nominal")
    results = run_episodes(env, controller, SLOW_SEEDS)
    assert [item.outcome for item in results] == ["success"] * len(SLOW_SEEDS)
