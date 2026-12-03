from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from analysis_data import populate


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "analyze_experiment_script", repo_root / "scripts" / "analyze_experiment.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config_file(tmp_path: Path, experiment_mapping: Callable[..., dict[str, Any]]) -> Path:
    path = tmp_path / "tiny.yaml"
    document = experiment_mapping(evaluation__splits={"id_test": 4, "calm_nominal": 4})
    path.write_text(yaml.safe_dump({"experiment": document}), encoding="utf-8")
    return path


def test_the_script_writes_tables_and_a_report(
    script: ModuleType,
    config_file: Path,
    tiny_experiment_configs: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    populate(tmp_path / "raw", "nominal", {"id_test": 4, "calm_nominal": 4}, seeds=(0, 1))
    status = script.main(
        [
            "--config",
            str(config_file),
            "--config-dir",
            str(tiny_experiment_configs),
            "--output-root",
            str(tmp_path / "raw"),
            "--summary-dir",
            str(tmp_path / "summary"),
            "--n-bootstrap",
            "50",
            "--n-permutations",
            "50",
        ]
    )
    output = capsys.readouterr().out
    assert status == 0
    assert f"report: {tmp_path / 'summary' / 'report.md'}" in output
    assert (tmp_path / "summary" / "hypothesis_tests.csv").is_file()


def test_the_script_reports_missing_results_and_invalid_options(
    script: ModuleType,
    config_file: Path,
    tiny_experiment_configs: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = ["--config", str(config_file), "--config-dir", str(tiny_experiment_configs)]
    with pytest.raises(SystemExit):
        script.main([*base, "--output-root", str(tmp_path / "empty")])
    assert "no completed evaluation" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        script.main([*base, "--output-root", str(tmp_path), "--n-bootstrap", "0"])
    assert "n_bootstrap" in capsys.readouterr().err


def test_sensitivity_defaults_to_the_main_raw_results(
    script: ModuleType, repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        script.main(
            [
                "--config",
                str(repo_root / "configs" / "experiments" / "sensitivity.yaml"),
                "--output-root",
                str(tmp_path / "none"),
                "--source-root",
                str(tmp_path / "nothing"),
            ]
        )
    assert "no completed evaluation" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        script.main(
            [
                "--config",
                str(repo_root / "configs" / "experiments" / "sensitivity.yaml"),
                "--output-root",
                str(tmp_path / "none"),
            ]
        )
    assert "no completed evaluation" in capsys.readouterr().err
