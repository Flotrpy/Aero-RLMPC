from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from analysis_data import populate

from aero_rlmpc.evaluation.runner import split_seeds
from aero_rlmpc.experiments import experiment_config_from_config
from aero_rlmpc.experiments.runner import build_plan, run_experiment
from aero_rlmpc.visualization import FIGURES, NO_RESULTS_MESSAGE, trajectory_stem


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_figures_script", repo_root / "scripts" / "make_figures.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(script: ModuleType, *arguments: object) -> int:
    return script.main([str(item) for item in arguments])


@pytest.mark.slow
def test_writes_every_figure_as_png_and_pdf(
    script: ModuleType, summary_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = run(
        script,
        "--experiment",
        "tiny",
        "--summary-dir",
        summary_dir,
        "--output-dir",
        tmp_path / "figures",
    )
    lines = capsys.readouterr().out.splitlines()
    assert status == 0
    names = {spec.name for spec in FIGURES}
    assert {path.stem for path in (tmp_path / "figures").iterdir()} == names
    assert len(lines) == 2 * len(names)
    for name in names:
        assert (tmp_path / "figures" / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        assert (tmp_path / "figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF")
    assert all(line.startswith(str(tmp_path / "figures")) for line in lines)


def test_selected_figures_are_written_in_both_formats(
    script: ModuleType, summary_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = run(
        script,
        "--experiment",
        "tiny",
        "--summary-dir",
        summary_dir,
        "--output-dir",
        tmp_path / "figures",
        "--figures",
        "success_rates",
        "learning_curves",
    )
    lines = capsys.readouterr().out.splitlines()
    assert status == 0
    assert sorted(path.name for path in (tmp_path / "figures").iterdir()) == [
        "learning_curves.pdf",
        "learning_curves.png",
        "success_rates.pdf",
        "success_rates.png",
    ]
    assert (tmp_path / "figures" / "success_rates.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "figures" / "success_rates.pdf").read_bytes().startswith(b"%PDF")
    assert len(lines) == 4


def test_format_and_condition_options_and_skipped_figures(
    script: ModuleType,
    summary_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    thinned = tmp_path / "summaries" / "thin"
    thinned.mkdir(parents=True)
    for path in summary_dir.iterdir():
        if path.name != "sensitivity_sweeps.csv":
            (thinned / path.name).write_bytes(path.read_bytes())
    status = run(
        script,
        "--experiment",
        "thin",
        "--summary-dir",
        thinned,
        "--output-dir",
        tmp_path / "out",
        "--format",
        "png",
        "--condition",
        "nominal",
        "--figures",
        "success_rates",
        "sensitivity",
    )
    output = capsys.readouterr().out
    assert status == 0
    assert "skipped sensitivity: the sensitivity_sweeps table is absent or has no rows" in output
    assert not list((tmp_path / "out").glob("*.pdf"))
    assert (tmp_path / "out" / "success_rates.png").is_file()


def test_missing_summaries_explain_that_there_are_no_results(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        run(script, "--experiment", "main", "--summary-dir", tmp_path / "none")
    assert raised.value.code == 2
    assert NO_RESULTS_MESSAGE in capsys.readouterr().err


def test_malformed_summaries_are_reported_as_errors(
    script: ModuleType, summary_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "success_rates.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run(script, "--experiment", "x", "--summary-dir", broken)
    assert "columns must be" in capsys.readouterr().err


def test_replays_trajectories_and_animation_for_every_requested_seed(
    script: ModuleType,
    summary_dir: Path,
    fast_configs: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seeds = split_seeds("id_test", 1, fast_configs)
    status = run(
        script,
        "--experiment",
        "tiny",
        "--summary-dir",
        summary_dir,
        "--output-dir",
        tmp_path / "out",
        "--format",
        "png",
        "--config-dir",
        fast_configs,
        "--figures",
        "success_rates",
        "--trajectory-seed",
        *seeds,
        "--trajectory-controllers",
        "baseline",
        "mpc",
        "ppo",
        "--animate",
        "--animation-stride",
        12,
    )
    output = capsys.readouterr().out
    assert status == 0
    assert "skipped ppo replay: no completed training run under --raw-root" in output
    for seed in seeds:
        for kind, suffix in (("xz", "png"), ("series", "png"), ("gif", "gif")):
            path = tmp_path / "out" / f"{trajectory_stem(kind, 'id_test', seed)}.{suffix}"
            assert path.is_file()


def test_trajectory_seed_outside_the_split_is_an_error(
    script: ModuleType, summary_dir: Path, fast_configs: Path, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit):
        run(
            script,
            "--experiment",
            "tiny",
            "--summary-dir",
            summary_dir,
            "--output-dir",
            tmp_path / "out",
            "--config-dir",
            fast_configs,
            "--figures",
            "success_rates",
            "--trajectory-seed",
            1,
        )


def test_learned_replays_use_the_lowest_completed_training_seed(
    script: ModuleType,
    summary_dir: Path,
    fast_configs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[tuple[str, Path | None]] = []
    original = script.controller_factory

    def recording(controller: str, run_dir: Path | None, checkpoint: str, config_dir: Path):
        requested.append((controller, run_dir))
        return original("baseline", None, checkpoint, config_dir)

    monkeypatch.setattr(script, "controller_factory", recording)
    monkeypatch.setattr(
        script,
        "discover_runs",
        lambda root, controller: {4: tmp_path / "four", 2: tmp_path / "two"},
    )
    seed = split_seeds("id_test", 1, fast_configs)[0]
    status = run(
        script,
        "--experiment",
        "tiny",
        "--summary-dir",
        summary_dir,
        "--output-dir",
        tmp_path / "out",
        "--format",
        "png",
        "--config-dir",
        fast_configs,
        "--figures",
        "success_rates",
        "--trajectory-seed",
        seed,
        "--trajectory-controllers",
        "ppo",
        "--raw-root",
        tmp_path / "raw",
    )
    assert status == 0
    assert requested == [("ppo", tmp_path / "two")]
    series = (tmp_path / "out" / f"{trajectory_stem('xz', 'id_test', seed)}.png").is_file()
    assert series


def test_per_episode_box_plots_come_from_the_raw_records(
    script: ModuleType, summary_dir: Path, tmp_path: Path
) -> None:
    populate(tmp_path / "raw", "nominal", {"id_test": 6}, seeds=(0, 1))
    status = run(
        script,
        "--experiment",
        "tiny",
        "--summary-dir",
        summary_dir,
        "--output-dir",
        tmp_path / "out",
        "--format",
        "png",
        "--figures",
        "success_rates",
        "--raw-root",
        tmp_path / "raw",
        "--episode-distributions",
    )
    assert status == 0
    for metric in script.DISTRIBUTION_METRICS:
        assert (tmp_path / "out" / f"episodes_{metric}_id_test.png").is_file()
    with pytest.raises(SystemExit):
        run(
            script,
            "--experiment",
            "tiny",
            "--summary-dir",
            summary_dir,
            "--output-dir",
            tmp_path / "out",
            "--figures",
            "success_rates",
            "--raw-root",
            tmp_path / "raw",
            "--episode-distributions",
            "--distribution-split",
            "ood_wind",
        )
    with pytest.raises(SystemExit):
        run(
            script,
            "--experiment",
            "tiny",
            "--summary-dir",
            summary_dir,
            "--episode-distributions",
        )


@pytest.mark.slow
def test_replays_real_trained_policies(
    script: ModuleType,
    summary_dir: Path,
    tiny_experiment_configs: Path,
    experiment_mapping: Callable[..., dict[str, Any]],
    tmp_path: Path,
) -> None:
    document = experiment_mapping(training__seeds={"start": 0, "count": 1}, training__fallback=None)
    plan = build_plan(
        experiment_config_from_config(document), tmp_path / "raw", tiny_experiment_configs
    )
    assert not run_experiment(plan, "train").failed
    seed = split_seeds("id_test", 1, tiny_experiment_configs)[0]
    status = run(
        script,
        "--experiment",
        "tiny",
        "--summary-dir",
        summary_dir,
        "--output-dir",
        tmp_path / "out",
        "--format",
        "png",
        "--config-dir",
        tiny_experiment_configs,
        "--figures",
        "success_rates",
        "--trajectory-seed",
        seed,
        "--trajectory-controllers",
        "baseline",
        "mpc",
        "ppo",
        "hybrid",
        "--raw-root",
        tmp_path / "raw",
    )
    assert status == 0
    assert (tmp_path / "out" / f"{trajectory_stem('series', 'id_test', seed)}.png").is_file()
