from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from aero_rlmpc.controllers.base import Controller
from aero_rlmpc.dynamics import ACTION_DIM, OMEGA, STATE_DIM, THETA, VX, VZ, X, Z, clip_action
from aero_rlmpc.envs import DescentEnv, make_env
from aero_rlmpc.evaluation.metrics import OUTCOMES
from aero_rlmpc.evaluation.runner import ControllerFactory, split_seeds
from aero_rlmpc.utils import validate_seed
from aero_rlmpc.visualization.style import (
    UNTRAINED,
    controller_style,
    finish_figure,
    new_figure,
    ordered_controllers,
)

STATE_SERIES = (
    ("Altitude z", Z),
    ("Horizontal position x", X),
    ("Vertical speed v_z", VZ),
    ("Horizontal speed v_x", VX),
    ("Tilt theta", THETA),
    ("Angular rate omega", OMEGA),
)
COMMAND_SERIES = (("Throttle command", 0), ("Torque command", 1))


def _readonly(name: str, value: object, shape: tuple[int, ...]) -> NDArray[np.float64]:
    array = np.array(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class EpisodeTrajectory:
    controller: str
    episode_seed: int
    split: str
    training_seed: int | None
    outcome: str
    dt: float
    pad_half_width: float
    states: NDArray[np.float64]
    commands: NDArray[np.float64]
    touchdown_state: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        controller_style(self.controller)
        object.__setattr__(self, "episode_seed", validate_seed(self.episode_seed))
        if self.training_seed is not None:
            object.__setattr__(self, "training_seed", validate_seed(self.training_seed))
        if not isinstance(self.split, str) or not self.split:
            raise ValueError(f"split must be a non-empty string, got {self.split!r}")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {list(OUTCOMES)}, got {self.outcome!r}")
        for name in ("dt", "pad_half_width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{name} must be a number, got {type(value).__name__}")
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {value}")
        steps = int(np.shape(self.commands)[0]) if np.ndim(self.commands) else 0
        if steps < 1:
            raise ValueError("a trajectory needs at least one step")
        object.__setattr__(self, "states", _readonly("states", self.states, (steps + 1, STATE_DIM)))
        object.__setattr__(
            self, "commands", _readonly("commands", self.commands, (steps, ACTION_DIM))
        )
        if self.touchdown_state is not None:
            object.__setattr__(
                self,
                "touchdown_state",
                _readonly("touchdown_state", self.touchdown_state, (STATE_DIM,)),
            )

    @property
    def steps(self) -> int:
        return int(self.commands.shape[0])

    @property
    def times(self) -> NDArray[np.float64]:
        return np.arange(self.steps + 1) * self.dt


def replay_episode(
    env: DescentEnv,
    controller: Controller,
    name: str,
    episode_seed: int,
    split: str,
    training_seed: int | None = None,
) -> EpisodeTrajectory:
    seed = validate_seed(episode_seed)
    observation, info = env.reset(options={"episode_seed": seed, "split": split})
    controller.reset(seed)
    states = [info["state"]]
    commands = []
    touchdown = None
    done = False
    while not done:
        action, _ = controller.act(observation)
        command = clip_action(action)
        observation, _, terminated, truncated, info = env.step(command)
        states.append(info["state"])
        commands.append(command)
        if info["touchdown_state"] is not None:
            touchdown = info["touchdown_state"]
        done = terminated or truncated
    return EpisodeTrajectory(
        controller=name,
        episode_seed=seed,
        split=split,
        training_seed=training_seed,
        outcome=info["outcome"],
        dt=env.config.timing.dt,
        pad_half_width=env.config.landing.pad_half_width,
        states=np.array(states),
        commands=np.array(commands),
        touchdown_state=touchdown,
    )


def replay_controllers(
    factories: Mapping[str, ControllerFactory],
    split: str,
    episode_seed: int,
    config_dir: str | os.PathLike[str] | None = None,
    training_seeds: Mapping[str, int] | None = None,
) -> tuple[EpisodeTrajectory, ...]:
    if not factories:
        raise ValueError("factories must not be empty")
    if episode_seed not in split_seeds(split, config_dir=config_dir):
        raise ValueError(f"episode seed {episode_seed} does not belong to the {split!r} split")
    seeds = {} if training_seeds is None else training_seeds
    env = make_env(split, config_dir)
    return tuple(
        replay_episode(env, factories[name](), name, episode_seed, split, seeds.get(name))
        for name in ordered_controllers(factories)
    )


def _check(trajectories: Sequence[EpisodeTrajectory]) -> None:
    if not trajectories:
        raise ValueError("trajectories must not be empty")
    names = [item.controller for item in trajectories]
    if len(set(names)) != len(names):
        raise ValueError("trajectories must have one entry per controller")
    if len({(item.episode_seed, item.split) for item in trajectories}) != 1:
        raise ValueError("every controller must be replayed on the same episode seed and split")


def trajectory_caption(trajectories: Sequence[EpisodeTrajectory]) -> str:
    _check(trajectories)
    first = trajectories[0]
    trained = [
        f"{item.controller} training seed {item.training_seed}"
        for item in trajectories
        if item.training_seed is not None
    ]
    untrained = [item.controller for item in trajectories if item.training_seed is None]
    seeds = ", ".join(trained) if trained else "none"
    if untrained:
        seeds += f" ({', '.join(untrained)}: {UNTRAINED})"
    outcomes = ", ".join(f"{item.controller} {item.outcome}" for item in trajectories)
    return (
        f"Replay of evaluation episode seed {first.episode_seed} on split {first.split}: identical "
        "initial state, atmosphere, wind and sensor noise for every controller. "
        f"n evaluation episodes (L2): 1. n independent training seeds (L1): {seeds}. "
        f"Outcomes: {outcomes}. A single episode illustrates behavior and is not evidence of a "
        "difference between controllers."
    )


def trajectory_figure(trajectories: Sequence[EpisodeTrajectory]) -> Figure:
    caption = trajectory_caption(trajectories)
    first = trajectories[0]
    figure = new_figure(6.5, 6.0)
    ax = figure.subplots()
    for item in trajectories:
        style = controller_style(item.controller)
        ax.plot(
            item.states[:, X],
            item.states[:, Z],
            color=style.color,
            marker=style.marker,
            markevery=max(item.steps // 8, 1),
            markersize=4,
            linewidth=1.4,
            label=f"{style.label} ({item.outcome})",
        )
        if item.touchdown_state is not None:
            ax.plot(
                item.touchdown_state[X],
                item.touchdown_state[Z],
                marker="X",
                color=style.color,
                markeredgecolor="black",
                markersize=9,
                linestyle="",
            )
    ax.plot(
        first.states[0, X],
        first.states[0, Z],
        marker="*",
        color="black",
        markersize=11,
        linestyle="",
        label="start",
    )
    ax.plot(
        [-first.pad_half_width, first.pad_half_width],
        [0.0, 0.0],
        color="black",
        linewidth=4,
        solid_capstyle="butt",
        label="landing pad",
    )
    ax.set_xlabel("Horizontal position x (normalized)")
    ax.set_ylabel("Altitude z (normalized)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    title = f"Trajectory, {first.split} episode seed {first.episode_seed}"
    return finish_figure(figure, title, caption)


def time_series_figure(trajectories: Sequence[EpisodeTrajectory]) -> Figure:
    caption = trajectory_caption(trajectories)
    first = trajectories[0]
    figure = new_figure(12.0, 6.0)
    axes = figure.subplots(2, 4).ravel()
    for item in trajectories:
        style = controller_style(item.controller)
        options = {"color": style.color, "linewidth": 1.3, "label": style.label}
        for ax, (_, column) in zip(axes, STATE_SERIES, strict=False):
            ax.plot(item.times, item.states[:, column], **options)
        for ax, (_, column) in zip(axes[len(STATE_SERIES) :], COMMAND_SERIES, strict=True):
            ax.step(item.times[:-1], item.commands[:, column], where="post", **options)
    titles = [title for title, _ in (*STATE_SERIES, *COMMAND_SERIES)]
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, fontsize=9)
        ax.axhline(0.0, color="black", linewidth=0.6)
        ax.set_xlabel("Time (normalized)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    title = f"Time series, {first.split} episode seed {first.episode_seed}"
    return finish_figure(figure, title, caption)
