from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from aero_rlmpc.experiments import CONTROLLERS
from aero_rlmpc.visualization import (
    CONTROLLER_STYLES,
    FORMATS,
    controller_style,
    count_caption,
    save_figure,
)
from aero_rlmpc.visualization.style import (
    figure_png,
    finish_figure,
    new_figure,
    offsets,
    ordered_controllers,
    ordered_splits,
    slot_width,
)


def test_every_controller_has_a_distinct_color_marker_and_label() -> None:
    assert tuple(CONTROLLER_STYLES) == CONTROLLERS
    for field in ("color", "marker", "label"):
        assert len({getattr(style, field) for style in CONTROLLER_STYLES.values()}) == 4
    assert controller_style("mpc") is CONTROLLER_STYLES["mpc"]


def test_unknown_controllers_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown controller 'lqr'"):
        controller_style("lqr")
    with pytest.raises(ValueError, match=r"unknown controllers \['lqr'\]"):
        ordered_controllers(["mpc", "lqr"])


def test_ordering_follows_the_experiment_order() -> None:
    assert ordered_controllers(["hybrid", "baseline", "ppo"]) == ["baseline", "ppo", "hybrid"]
    assert ordered_splits(["zzz", "ood_wind", "id_test", "aaa"]) == [
        "id_test",
        "ood_wind",
        "aaa",
        "zzz",
    ]


def test_offsets_are_centered_and_fit_the_slot() -> None:
    shifts = offsets(4)
    assert shifts.sum() == pytest.approx(0.0)
    assert slot_width(4) == pytest.approx(0.2)
    assert shifts[1] - shifts[0] == pytest.approx(slot_width(4))
    assert offsets(1)[0] == pytest.approx(0.0)


def test_new_figure_uses_the_agg_canvas_without_pyplot() -> None:
    figure = new_figure(4.0, 3.0)
    assert isinstance(figure.canvas, FigureCanvasAgg)
    assert tuple(figure.get_size_inches()) == (4.0, 3.0)


def test_finish_figure_adds_title_and_wrapped_caption() -> None:
    figure = finish_figure(new_figure(4.0, 3.0), "A title", "word " * 80)
    assert figure.get_suptitle() == "A title"
    assert len(figure.texts[-1].get_text().splitlines()) > 1


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "controller": ["baseline", "ppo", "ppo", "hybrid", None],
            "n_training_seeds": [0, 4, 4, 4, None],
            "split": ["id_test", "id_test", "ood_wind", "id_test", None],
            "n_episodes": [50, 50, 40, 50, None],
        }
    )


def test_count_caption_states_seeds_and_episodes_separately() -> None:
    text = count_caption(frame())
    assert "n independent training seeds (L1): ppo 4, hybrid 4 (baseline: not trained)" in text
    assert "n evaluation episodes per policy (L2) by split: id_test 50, ood_wind 40" in text


def test_count_caption_without_trained_controllers_or_splits() -> None:
    rows = frame()[frame()["controller"] == "baseline"]
    text = count_caption(rows, by=None, episodes="validation episodes")
    assert text == (
        "n independent training seeds (L1): none (baseline: not trained). "
        "n validation episodes (L2): 50."
    )


def test_count_caption_without_untrained_controllers() -> None:
    rows = frame()[frame()["controller"] == "ppo"]
    assert "(L1): ppo 4. n" in count_caption(rows)


def test_save_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    figure = new_figure(3.0, 2.0)
    figure.subplots().plot([0, 1], [0, 1])
    paths = save_figure(figure, tmp_path / "nested" / "figure")
    assert [path.name for path in paths] == ["figure.png", "figure.pdf"]
    assert paths[0].read_bytes().startswith(b"\x89PNG")
    assert paths[1].read_bytes().startswith(b"%PDF")
    assert FORMATS == ("png", "pdf")


def test_save_figure_deduplicates_and_validates_formats(tmp_path: Path) -> None:
    figure = new_figure(3.0, 2.0)
    assert len(save_figure(figure, tmp_path / "once", ["png", "png"])) == 1
    with pytest.raises(ValueError, match="must not be empty"):
        save_figure(figure, tmp_path / "none", [])
    with pytest.raises(ValueError, match=r"unknown figure formats \['svg'\]"):
        save_figure(figure, tmp_path / "bad", ["png", "svg"])


def test_figure_png_returns_png_bytes_without_touching_disk() -> None:
    figure = new_figure(3.0, 2.0)
    figure.subplots().plot([0, 1], [1, 0])
    data = figure_png(figure, dpi=50)
    assert data.startswith(b"\x89PNG")
