from __future__ import annotations

import io
import os
import textwrap
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from aero_rlmpc.experiments.config import CONTROLLERS, TEST_SPLITS

FORMATS = ("png", "pdf")
DPI = 200
SCREEN_DPI = 100
CAPTION_WIDTH = 118
SPLIT_ORDER = ("validation", *TEST_SPLITS)
UNTRAINED = "not trained"


@dataclass(frozen=True)
class ControllerStyle:
    color: str
    marker: str
    hatch: str
    label: str


CONTROLLER_STYLES = MappingProxyType(
    {
        "baseline": ControllerStyle("#0072B2", "o", "", "C1 baseline"),
        "mpc": ControllerStyle("#E69F00", "s", "//", "C2 MPC-inspired"),
        "ppo": ControllerStyle("#009E73", "^", "..", "C3 PPO"),
        "hybrid": ControllerStyle("#CC79A7", "D", "xx", "C4 hybrid"),
    }
)


def controller_style(controller: str) -> ControllerStyle:
    if controller not in CONTROLLER_STYLES:
        raise ValueError(f"unknown controller {controller!r}; expected one of {list(CONTROLLERS)}")
    return CONTROLLER_STYLES[controller]


def ordered_controllers(values: Iterable[str]) -> list[str]:
    present = set(values)
    unknown = sorted(present - set(CONTROLLERS))
    if unknown:
        raise ValueError(f"unknown controllers {unknown}; expected a subset of {list(CONTROLLERS)}")
    return [name for name in CONTROLLERS if name in present]


def ordered_splits(values: Iterable[str]) -> list[str]:
    present = set(values)
    known = [name for name in SPLIT_ORDER if name in present]
    return known + sorted(present - set(SPLIT_ORDER))


def new_figure(width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def finish_figure(figure: Figure, title: str, caption: str) -> Figure:
    lines = textwrap.wrap(caption, CAPTION_WIDTH)
    figure.suptitle(title, fontsize=12, fontweight="bold")
    figure.text(0.01, 0.01, "\n".join(lines), ha="left", va="bottom", fontsize=7.5, color="#333333")
    bottom = 0.025 + 0.027 * len(lines)
    figure.set_layout_engine("constrained", rect=(0.0, bottom, 1.0, 1.0 - bottom))
    return figure


def _count_text(values: pd.Series) -> str:
    return ", ".join(f"{name} {int(count)}" for name, count in values.items())


def count_caption(
    frame: pd.DataFrame,
    *,
    by: str | None = "split",
    episodes: str = "evaluation episodes per policy",
) -> str:
    rows = frame.dropna(subset=["controller"])
    seeds = rows.groupby("controller")["n_training_seeds"].max().fillna(0)
    ordered = seeds.reindex(ordered_controllers(seeds.index))
    trained = ordered[ordered > 0]
    untrained = [name for name, count in ordered.items() if count == 0]
    seed_text = _count_text(trained) if len(trained) else "none"
    if untrained:
        seed_text += f" ({', '.join(untrained)}: {UNTRAINED})"
    if by is None:
        episode_text = ", ".join(str(int(value)) for value in sorted(rows["n_episodes"].unique()))
    else:
        counts = rows.groupby(by)["n_episodes"].max()
        episode_text = _count_text(counts.reindex(ordered_splits(counts.index)))
    scope = "" if by is None else f" by {by}"
    return (
        f"n independent training seeds (L1): {seed_text}. n {episodes} (L2){scope}: {episode_text}."
    )


def save_figure(
    figure: Figure, stem: str | os.PathLike[str], formats: Sequence[str] = FORMATS
) -> tuple[Path, ...]:
    if not formats:
        raise ValueError("formats must not be empty")
    unknown = sorted(set(formats) - set(FORMATS))
    if unknown:
        raise ValueError(f"unknown figure formats {unknown}; expected a subset of {list(FORMATS)}")
    base = Path(stem)
    base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in dict.fromkeys(formats):
        path = base.parent / f"{base.name}.{name}"
        figure.savefig(path, format=name, dpi=DPI)
        paths.append(path)
    return tuple(paths)


def slot_width(count: int, width: float = 0.8) -> float:
    return width / count


def offsets(count: int, width: float = 0.8) -> np.ndarray:
    slot = slot_width(count, width)
    return (np.arange(count) + 0.5) * slot - width / 2


def figure_png(figure: Figure, dpi: int = DPI) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()
