from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from matplotlib.figure import Figure

from aero_rlmpc.controllers import BaselineController
from aero_rlmpc.envs import make_env
from aero_rlmpc.evaluation.runner import split_seeds
from aero_rlmpc.experiments.runner import controller_factory
from aero_rlmpc.visualization.trajectories import (
    EpisodeTrajectory,
    replay_controllers,
    replay_episode,
    time_series_figure,
    trajectory_caption,
    trajectory_figure,
)

Trajectories = tuple[EpisodeTrajectory, ...]


def make_trajectory(**changes: object) -> EpisodeTrajectory:
    fields: dict[str, object] = {
        "controller": "baseline",
        "episode_seed": 100_000,
        "split": "id_test",
        "training_seed": None,
        "outcome": "timeout",
        "dt": 0.1,
        "pad_half_width": 0.05,
        "states": np.zeros((4, 6)),
        "commands": np.zeros((3, 2)),
    }
    fields.update(changes)
    return EpisodeTrajectory(**fields)  # type: ignore[arg-type]


def test_replays_share_the_episode_and_run_each_controller(
    episode_trajectories: Trajectories,
) -> None:
    assert [item.controller for item in episode_trajectories] == ["baseline", "mpc"]
    assert len({(item.episode_seed, item.split) for item in episode_trajectories}) == 1
    first, second = episode_trajectories
    assert np.array_equal(first.states[0], second.states[0])
    for item in episode_trajectories:
        assert item.states.shape == (item.steps + 1, 6)
        assert item.commands.shape == (item.steps, 2)
        assert item.times[-1] == pytest.approx(item.steps * item.dt)
        assert not item.states.flags.writeable
        assert item.training_seed is None


def test_replay_matches_a_direct_rerun_of_the_same_seed(
    fast_configs, episode_trajectories: Trajectories
) -> None:
    env = make_env("id_test", fast_configs)
    controller = controller_factory("baseline", None, "final", fast_configs)()
    assert isinstance(controller, BaselineController)
    again = replay_episode(
        env, controller, "baseline", episode_trajectories[0].episode_seed, "id_test", 7
    )
    assert again.training_seed == 7
    assert np.array_equal(again.states, episode_trajectories[0].states)
    assert again.outcome == episode_trajectories[0].outcome


def test_replay_controllers_validates_requests(fast_configs) -> None:
    factory = controller_factory("baseline", None, "final", fast_configs)
    seed = split_seeds("id_test", 1, fast_configs)[0]
    with pytest.raises(ValueError, match="factories must not be empty"):
        replay_controllers({}, "id_test", seed, fast_configs)
    with pytest.raises(ValueError, match="does not belong to the 'id_test' split"):
        replay_controllers({"baseline": factory}, "id_test", 1, fast_configs)
    result = replay_controllers(
        {"baseline": factory}, "id_test", seed, fast_configs, {"baseline": 4}
    )
    assert result[0].training_seed == 4


def test_trajectory_validates_fields() -> None:
    assert make_trajectory(touchdown_state=np.zeros(6)).touchdown_state is not None
    with pytest.raises(ValueError, match="unknown controller"):
        make_trajectory(controller="lqr")
    with pytest.raises(ValueError, match="outcome must be one of"):
        make_trajectory(outcome="crashed")
    with pytest.raises(ValueError, match="split must be a non-empty string"):
        make_trajectory(split="")
    with pytest.raises(TypeError, match="dt must be a number"):
        make_trajectory(dt="0.1")
    with pytest.raises(ValueError, match="pad_half_width must be positive"):
        make_trajectory(pad_half_width=0.0)
    with pytest.raises(ValueError, match="at least one step"):
        make_trajectory(commands=np.zeros((0, 2)), states=np.zeros((1, 6)))
    with pytest.raises(ValueError, match="at least one step"):
        make_trajectory(commands=1.0)
    with pytest.raises(ValueError, match="states must have shape"):
        make_trajectory(states=np.zeros((3, 6)))
    with pytest.raises(ValueError, match="commands must be finite"):
        make_trajectory(commands=np.full((3, 2), math.nan))
    with pytest.raises(ValueError, match="touchdown_state must have shape"):
        make_trajectory(touchdown_state=np.zeros(3))
    with pytest.raises(TypeError, match="seed must be an integer"):
        make_trajectory(episode_seed=1.5)
    with pytest.raises(ValueError, match="seed must satisfy"):
        make_trajectory(training_seed=-1)


def test_caption_states_one_episode_and_training_seeds_separately() -> None:
    baseline = make_trajectory()
    learned = make_trajectory(controller="ppo", training_seed=3, outcome="success")
    caption = trajectory_caption([baseline, learned])
    assert "episode seed 100000 on split id_test" in caption
    assert "n evaluation episodes (L2): 1" in caption
    assert (
        "n independent training seeds (L1): ppo training seed 3 (baseline: not trained)" in caption
    )
    assert "baseline timeout, ppo success" in caption
    assert "none (baseline: not trained)" in trajectory_caption([baseline])
    assert trajectory_caption([learned]).count("not trained") == 0


def test_caption_requires_the_same_episode_for_every_controller() -> None:
    first = make_trajectory()
    with pytest.raises(ValueError, match="must not be empty"):
        trajectory_caption([])
    with pytest.raises(ValueError, match="one entry per controller"):
        trajectory_caption([first, first])
    other = dataclasses.replace(make_trajectory(controller="mpc"), episode_seed=100_001)
    with pytest.raises(ValueError, match="same episode seed and split"):
        trajectory_caption([first, other])


def test_trajectory_figure_plots_x_z_with_pad_and_touchdown(
    episode_trajectories: Trajectories,
) -> None:
    figure = trajectory_figure(episode_trajectories)
    (ax,) = figure.axes
    assert isinstance(figure, Figure)
    assert ax.get_xlabel() == "Horizontal position x (normalized)"
    assert ax.get_ylabel() == "Altitude z (normalized)"
    assert figure.get_suptitle().startswith("Trajectory, id_test episode seed")
    labels = [item.get_text() for item in ax.get_legend().get_texts()]
    assert "landing pad" in labels
    assert "start" in labels
    assert any(label.startswith("C1 baseline") for label in labels)
    assert "n evaluation episodes (L2): 1" in " ".join(
        " ".join(item.get_text().split()) for item in figure.texts
    )


def test_trajectory_figure_marks_touchdown_when_present() -> None:
    plain = trajectory_figure([make_trajectory()])
    landed = trajectory_figure(
        [make_trajectory(outcome="success", touchdown_state=np.array([0.01, 0, 0, -0.1, 0, 0]))]
    )
    assert len(landed.axes[0].lines) == len(plain.axes[0].lines) + 1


def test_time_series_figure_has_state_and_command_panels(
    episode_trajectories: Trajectories,
) -> None:
    figure = time_series_figure(episode_trajectories)
    titles = [ax.get_title() for ax in figure.axes]
    assert titles == [
        "Altitude z",
        "Horizontal position x",
        "Vertical speed v_z",
        "Horizontal speed v_x",
        "Tilt theta",
        "Angular rate omega",
        "Throttle command",
        "Torque command",
    ]
    assert figure.axes[0].get_xlabel() == "Time (normalized)"
    assert len(figure.axes[0].lines) == 3


def test_a_landing_replay_records_the_touchdown_state(repo_root) -> None:
    configs = repo_root / "configs"
    seed = split_seeds("calm_nominal", 1, configs)[0]
    factory = controller_factory("baseline", None, "final", configs)
    (landing,) = replay_controllers({"baseline": factory}, "calm_nominal", seed, configs)
    assert landing.outcome in ("success", "hard_touchdown")
    assert landing.touchdown_state is not None
    assert landing.touchdown_state.shape == (6,)
