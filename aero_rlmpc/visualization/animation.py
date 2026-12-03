from __future__ import annotations

import importlib.util
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from aero_rlmpc.dynamics import X, Z
from aero_rlmpc.visualization.style import controller_style, finish_figure, new_figure
from aero_rlmpc.visualization.trajectories import EpisodeTrajectory, trajectory_caption

DEFAULT_FPS = 20


class AnimationUnavailableError(RuntimeError):
    pass


def pillow_available() -> bool:
    return importlib.util.find_spec("PIL") is not None


def save_animation(
    trajectories: Sequence[EpisodeTrajectory],
    path: str | os.PathLike[str],
    fps: int = DEFAULT_FPS,
    stride: int = 1,
) -> Path:
    if not pillow_available():
        raise AnimationUnavailableError(
            "saving a GIF animation needs Pillow; install it with `pip install pillow`"
        )
    for name, value in (("fps", fps), ("stride", stride)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    caption = trajectory_caption(trajectories)
    first = trajectories[0]
    figure = new_figure(6.0, 5.6)
    ax = figure.subplots()
    ax.plot(
        [-first.pad_half_width, first.pad_half_width],
        [0.0, 0.0],
        color="black",
        linewidth=4,
        solid_capstyle="butt",
    )
    lines = []
    heads = []
    for item in trajectories:
        style = controller_style(item.controller)
        (line,) = ax.plot([], [], color=style.color, linewidth=1.4, label=style.label)
        (head,) = ax.plot([], [], color=style.color, marker=style.marker, linestyle="")
        lines.append(line)
        heads.append(head)
    everything = np.concatenate([item.states[:, [X, Z]] for item in trajectories])
    margin = 0.05 * np.ptp(everything, axis=0) + 1e-3
    low, high = everything.min(axis=0) - margin, everything.max(axis=0) + margin
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_xlabel("Horizontal position x (normalized)")
    ax.set_ylabel("Altitude z (normalized)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    finish_figure(figure, f"Replay, {first.split} episode seed {first.episode_seed}", caption)
    frames = range(0, max(item.steps for item in trajectories) + 1, stride)

    def draw(frame: int) -> list:
        for item, line, head in zip(trajectories, lines, heads, strict=True):
            upto = min(frame, item.steps) + 1
            line.set_data(item.states[:upto, X], item.states[:upto, Z])
            head.set_data(item.states[upto - 1 : upto, X], item.states[upto - 1 : upto, Z])
        return [*lines, *heads]

    animation = FuncAnimation(figure, draw, frames=frames, blit=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    animation.save(target, writer=PillowWriter(fps=fps), dpi=80)
    return target
