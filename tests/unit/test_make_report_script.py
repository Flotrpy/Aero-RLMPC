from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from viz_data import thin_summary

from aero_rlmpc.visualization import NO_RESULTS_MESSAGE


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_report_script", repo_root / "scripts" / "make_report.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_writes_a_self_contained_utf8_report(
    script: ModuleType, summary_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    summary_dir = thin_summary(summary_dir, tmp_path / "thin")
    output = tmp_path / "out" / "report.html"
    status = script.main(
        [
            "--experiment",
            "tiny",
            "--summary-dir",
            str(summary_dir),
            "--figure-dir",
            str(tmp_path / "none"),
            "--output",
            str(output),
            "--condition",
            "nominal",
        ]
    )
    text = output.read_text(encoding="utf-8")
    assert status == 0
    assert capsys.readouterr().out.strip() == str(output)
    assert text.startswith("<!doctype html>")
    assert "Controller comparison" in text
    assert "data:image/png;base64," in text
    assert "\r" not in text


def test_without_summaries_the_report_only_carries_the_message(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "report.html"
    status = script.main(
        ["--experiment", "main", "--summary-dir", str(tmp_path / "none"), "--output", str(output)]
    )
    assert status == 0
    assert NO_RESULTS_MESSAGE in capsys.readouterr().out
    text = output.read_text(encoding="utf-8")
    assert NO_RESULTS_MESSAGE in text
    assert "<table" not in text


def test_bad_inputs_are_reported_as_errors(
    script: ModuleType, summary_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        script.main(
            [
                "--experiment",
                "tiny",
                "--summary-dir",
                str(summary_dir),
                "--output",
                str(tmp_path / "r.html"),
                "--condition",
                "other",
            ]
        )
    assert "unknown condition 'other'" in capsys.readouterr().err
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "success_rates.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        script.main(
            [
                "--experiment",
                "x",
                "--summary-dir",
                str(broken),
                "--output",
                str(tmp_path / "b.html"),
            ]
        )
    assert "columns must be" in capsys.readouterr().err
