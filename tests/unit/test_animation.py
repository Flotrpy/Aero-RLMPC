from __future__ import annotations

from pathlib import Path

import pytest

from aero_rlmpc.visualization import animation
from aero_rlmpc.visualization.animation import AnimationUnavailableError, save_animation
from aero_rlmpc.visualization.trajectories import EpisodeTrajectory

pytestmark = pytest.mark.skipif(not animation.pillow_available(), reason="Pillow is not installed")


def test_saves_a_gif_animation(
    tmp_path: Path, episode_trajectories: tuple[EpisodeTrajectory, ...]
) -> None:
    path = save_animation(
        episode_trajectories, tmp_path / "nested" / "replay.gif", fps=10, stride=12
    )
    assert path.read_bytes().startswith(b"GIF8")


def test_rejects_bad_parameters_and_empty_trajectories(
    tmp_path: Path, episode_trajectories: tuple[EpisodeTrajectory, ...]
) -> None:
    for name in ("fps", "stride"):
        with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
            save_animation(episode_trajectories, tmp_path / "x.gif", **{name: 0})
    with pytest.raises(ValueError, match="must not be empty"):
        save_animation([], tmp_path / "x.gif")


def test_missing_pillow_is_a_clear_error(
    tmp_path: Path,
    episode_trajectories: tuple[EpisodeTrajectory, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(animation.importlib.util, "find_spec", lambda name: None)
    assert not animation.pillow_available()
    with pytest.raises(AnimationUnavailableError, match="needs Pillow"):
        save_animation(episode_trajectories, tmp_path / "x.gif")
    assert not (tmp_path / "x.gif").exists()
