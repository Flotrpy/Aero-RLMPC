from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path

import pandas as pd
import pytest
from viz_data import thin_summary

from aero_rlmpc.visualization import (
    NO_RESULTS_MESSAGE,
    load_experiment,
    save_figure,
    trajectory_stem,
)
from aero_rlmpc.visualization.dashboard_data import ExperimentData
from aero_rlmpc.visualization.html_report import (
    empty_report,
    frame_html,
    image_html,
    render_report,
)
from aero_rlmpc.visualization.plots import success_rate_figure

SECTIONS = (
    "Overview",
    "Controller comparison",
    "Touchdown errors",
    "Tracking and effort",
    "Robustness",
    "Training",
    "Statistics",
    "Trajectory viewer",
    "Full analysis report",
)


def test_empty_report_has_only_the_message_and_no_numbers() -> None:
    text = empty_report()
    assert text.startswith("<!doctype html>")
    assert NO_RESULTS_MESSAGE in text
    assert "<table" not in text
    assert "<img" not in text


def test_frame_and_image_helpers_escape_content() -> None:
    assert "none here" in frame_html(None, "none here")
    assert "none here" in frame_html(pd.DataFrame({"a": []}), "none here")
    table = frame_html(pd.DataFrame({"a": ["<b>x</b>"], "b": [0.123456789], "c": [math.nan]}), "")
    assert "&lt;b&gt;x&lt;/b&gt;" in table
    assert "0.1235" in table
    assert ">-<" in table
    image = image_html(b"png", 'a "quoted" <alt>')
    assert 'alt="a &quot;quoted&quot; &lt;alt&gt;"' in image
    assert image.endswith('src="data:image/png;base64,cG5n">')


@pytest.fixture(scope="module")
def full_text(summary_dir: Path) -> str:
    return render_report(load_experiment(summary_dir), "nominal")


def slim(summary_dir: Path, tmp_path: Path, **changes: object) -> ExperimentData:
    data = load_experiment(thin_summary(summary_dir, tmp_path / "thin"))
    return dataclasses.replace(data, **changes)


@pytest.mark.slow
def test_report_is_self_contained_and_covers_every_page(full_text: str) -> None:
    text = full_text
    for title in SECTIONS:
        assert f"<h2>{title}</h2>" in text
    assert text.count("data:image/png;base64,") == 9
    assert not re.search(r'(src|href)="https?:', text)
    assert "<script" not in text
    assert "n independent training seeds (L1)" in text
    assert "selection bias" in text
    assert "<title>Aero-RLMPC results report: tiny</title>" in text
    assert "H1:id_test" in text
    assert "No replayed trajectories were found" in text
    assert "Sensitivity sweeps (exploratory)" in text


def test_report_embeds_replayed_trajectories_and_escapes_the_analysis_text(
    summary_dir: Path, tmp_path: Path
) -> None:
    figure = success_rate_figure(pd.read_csv(summary_dir / "success_rates.csv"))
    for kind in ("xz", "series"):
        save_figure(figure, tmp_path / trajectory_stem(kind, "id_test", 100001), ["png"])
    save_figure(figure, tmp_path / trajectory_stem("xz", "id_test", 100002), ["png"])
    data = slim(summary_dir, tmp_path, report="# Title <script>alert(1)")
    text = render_report(data, "nominal", tmp_path)
    assert "<h3>id_test, episode seed 100001</h3>" in text
    assert text.count("data:image/png;base64,") == 8
    assert "&lt;script&gt;alert(1)" in text
    assert "<script" not in text


def test_report_without_optional_tables_or_report_text(summary_dir: Path, tmp_path: Path) -> None:
    data = slim(summary_dir, tmp_path, report=None, environment=None)
    optional = ("hypothesis_tests", "sensitivity_sweeps", "ablation_effects")
    tables = {name: frame for name, frame in data.tables.items() if name not in optional}
    text = render_report(dataclasses.replace(data, tables=tables), "nominal")
    assert "No confirmatory hypothesis tests in this experiment" in text
    assert "Full analysis report" not in text
    assert "Hardware: unknown" in text
    assert "Sensitivity sweeps (exploratory)" not in text
    assert "not available (the descriptive table has no rows for metric" in text
