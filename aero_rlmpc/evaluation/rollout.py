from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from aero_rlmpc.controllers.base import Controller
from aero_rlmpc.dynamics import clip_action
from aero_rlmpc.envs import DescentEnv
from aero_rlmpc.utils import validate_seed

_STEP_LIMIT_OUTCOME = "max_steps"


@dataclass(frozen=True)
class EpisodeResult:
    episode_seed: int
    split: str | None
    outcome: str
    steps: int
    total_reward: float
    terminal_state: tuple[float, ...]
    touchdown_state: tuple[float, ...] | None
    control_effort: float
    soft_violation_steps: int

    @property
    def success(self) -> bool:
        return self.outcome == "success"


def run_episode(
    env: DescentEnv,
    controller: Controller,
    episode_seed: int,
    split: str | None = None,
    max_steps: int | None = None,
) -> EpisodeResult:
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
    ):
        raise ValueError(f"max_steps must be a positive integer or None, got {max_steps!r}")
    seed = validate_seed(episode_seed)
    options: dict[str, object] = {"episode_seed": seed}
    if split is not None:
        options["split"] = split
    observation, info = env.reset(options=options)
    controller.reset(seed)
    hover = np.array([env.scenario.vehicle.hover_throttle, 0.0])
    dt = env.config.timing.dt
    steps = violations = 0
    total_reward = effort = 0.0
    touchdown = None
    done = False
    while not done and (max_steps is None or steps < max_steps):
        action, _ = controller.act(observation)
        command = clip_action(action)
        observation, reward, terminated, truncated, info = env.step(command)
        steps += 1
        total_reward += reward
        effort += float(np.sum((command - hover) ** 2)) * dt
        violations += bool(info["soft_constraint_violation"])
        if info["touchdown_state"] is not None:
            touchdown = tuple(float(value) for value in info["touchdown_state"])
        done = terminated or truncated
    return EpisodeResult(
        episode_seed=seed,
        split=info["split"],
        outcome=info["outcome"] if done else _STEP_LIMIT_OUTCOME,
        steps=steps,
        total_reward=total_reward,
        terminal_state=tuple(float(value) for value in info["state"]),
        touchdown_state=touchdown,
        control_effort=effort,
        soft_violation_steps=violations,
    )


def run_episodes(
    env: DescentEnv,
    controller: Controller,
    seeds: Iterable[int],
    split: str | None = None,
) -> list[EpisodeResult]:
    return [run_episode(env, controller, seed, split) for seed in seeds]
