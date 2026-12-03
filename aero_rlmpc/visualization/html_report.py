from __future__ import annotations

import base64
import html
import os
from pathlib import Path

import pandas as pd

from aero_rlmpc.visualization.dashboard_data import (
    NO_RESULTS_MESSAGE,
    PAGE_FIGURES,
    ExperimentData,
    comparison_rows,
    failure_rows,
    metric_rows,
    overview,
    statistics_rows,
    success_rows,
    training_rows,
    trajectory_files,
    trajectory_index,
)
from aero_rlmpc.visualization.figure_set import FIGURE_SPECS, build_figures
from aero_rlmpc.visualization.style import SCREEN_DPI, figure_png

DISCLAIMER = (
    "Educational and non-operational: normalized toy physics and a synthetic atmosphere. "
    "This report is generated from committed summary tables and figures only."
)
COUNTS_NOTE = (
    "Every number states n independent training seeds (L1) and n evaluation episodes (L2) "
    "separately; primary outcomes cover all episodes, touchdown-conditional ones are secondary."
)
STYLE = """
body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; padding: 0 1rem;
  line-height: 1.45; color: #1a1a1a; background: #ffffff; }
h1, h2, h3 { line-height: 1.2; }
table { border-collapse: collapse; margin: 0.5rem 0 1.5rem; font-size: 0.82rem; }
th, td { border: 1px solid #bbb; padding: 0.2rem 0.5rem; text-align: right; }
th { background: #eee; }
img { max-width: 100%; height: auto; border: 1px solid #ddd; }
pre { white-space: pre-wrap; background: #f6f6f6; padding: 0.75rem; font-size: 0.8rem; }
.note { color: #444; font-size: 0.9rem; }
.empty { padding: 1rem; border: 1px solid #bbb; background: #f6f6f6; }
@media (prefers-color-scheme: dark) {
  body { color: #e8e8e8; background: #161616; }
  th { background: #2a2a2a; }
  th, td { border-color: #555; }
  pre, .empty { background: #222; border-color: #555; }
  .note { color: #bbb; }
}
"""


def _format(value: float) -> str:
    return f"{value:.4g}"


def frame_html(frame: pd.DataFrame | None, empty: str) -> str:
    if frame is None or frame.empty:
        return f'<p class="note">{html.escape(empty)}</p>'
    return frame.to_html(index=False, na_rep="-", float_format=_format, border=0)


def image_html(png: bytes, alt: str) -> str:
    encoded = base64.b64encode(png).decode("ascii")
    return f'<img alt="{html.escape(alt, quote=True)}" src="data:image/png;base64,{encoded}">'


def page(title: str, body: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n"
        f"<body>\n{body}\n</body>\n</html>\n"
    )


def empty_report() -> str:
    body = (
        "<h1>Aero-RLMPC results report</h1>\n"
        f'<p class="note">{html.escape(DISCLAIMER)}</p>\n'
        f'<p class="empty">{html.escape(NO_RESULTS_MESSAGE)}</p>'
    )
    return page("Aero-RLMPC results report", body)


def _figures_html(data: ExperimentData, condition: str, section: str) -> str:
    figures, skipped = build_figures(data.tables, condition, PAGE_FIGURES[section])
    parts = []
    for name, figure in figures.items():
        title = FIGURE_SPECS[name].title
        parts.append(
            f"<h3>{html.escape(title)}</h3>\n{image_html(figure_png(figure, SCREEN_DPI), title)}"
        )
    for name, reason in skipped.items():
        title = FIGURE_SPECS[name].title
        parts.append(
            f'<p class="note">{html.escape(title)}: not available ({html.escape(reason)}).</p>'
        )
    return "\n".join(parts)


def _overview_html(data: ExperimentData) -> str:
    info = overview(data)
    seeds = pd.DataFrame(
        [
            {"controller": name, "n_training_seeds": count}
            for name, count in info.n_training_seeds.items()
        ]
    )
    episodes = pd.DataFrame(
        [{"split": name, "n_episodes": count} for name, count in info.n_episodes.items()]
    )
    hours = "unknown" if info.cpu_hours is None else f"{info.cpu_hours:.3f}"
    facts = [
        f"Experiment: {info.name}",
        f"Conditions: {', '.join(info.conditions)}",
        f"Training runs: {info.training_runs}; steps completed: {info.training_steps:,}; "
        f"incomplete runs: {info.incomplete_runs}",
        f"CPU-hours spent: {hours}",
        f"Hardware: {info.hardware or 'unknown'}",
        f"Git commit: {info.git_commit or 'unknown'} (dirty: {info.git_dirty})",
    ]
    items = "".join(f"<li>{html.escape(fact)}</li>" for fact in facts)
    return (
        f"<ul>{items}</ul>\n<h3>Independent training seeds per controller</h3>\n"
        f"{frame_html(seeds, 'none')}\n<h3>Evaluation episodes per policy and split</h3>\n"
        f"{frame_html(episodes, 'none')}"
    )


def _trajectories_html(figure_dir: Path | None) -> str:
    index = {} if figure_dir is None else trajectory_index(trajectory_files(figure_dir))
    if not index:
        return '<p class="note">No replayed trajectories were found next to the figures.</p>'
    parts = []
    for (split, seed), files in index.items():
        parts.append(f"<h3>{html.escape(split)}, episode seed {seed}</h3>")
        for kind in ("xz", "series"):
            if kind in files:
                parts.append(image_html(files[kind].read_bytes(), f"{kind} {split} {seed}"))
    return "\n".join(parts)


def _statistics_html(data: ExperimentData, condition: str) -> str:
    tests = statistics_rows(data)
    if tests is not None:
        return frame_html(tests, "No rows.")
    note = (
        '<p class="note">No confirmatory hypothesis tests in this experiment; primary '
        "comparisons follow.</p>"
    )
    return note + "\n" + frame_html(comparison_rows(data, condition), "No comparison rows.")


def render_report(
    data: ExperimentData, condition: str, figure_dir: str | os.PathLike[str] | None = None
) -> str:
    sections = [
        ("Overview", _overview_html(data)),
        (
            "Controller comparison",
            "\n".join(
                [
                    _figures_html(data, condition, "Controller comparison"),
                    "<h3>Success rates (Wilson 95% intervals)</h3>",
                    frame_html(success_rows(data, condition), "No success-rate rows."),
                    "<h3>Failure categories</h3>",
                    frame_html(failure_rows(data, condition), "No failure-category rows."),
                ]
            ),
        ),
        (
            "Touchdown errors",
            "\n".join(
                [
                    '<p class="note">Secondary metrics exist only for episodes that touch down, '
                    "so comparisons across controllers can be affected by selection bias.</p>",
                    _figures_html(data, condition, "Touchdown errors"),
                    frame_html(metric_rows(data, condition, ("secondary",)), "No touchdown rows."),
                ]
            ),
        ),
        (
            "Tracking and effort",
            "\n".join(
                [
                    _figures_html(data, condition, "Tracking & effort"),
                    frame_html(metric_rows(data, condition, ("primary",)), "No primary rows."),
                ]
            ),
        ),
        (
            "Robustness",
            "\n".join(
                [
                    _figures_html(data, condition, "Robustness"),
                    *(
                        f"<h3>{title}</h3>\n{frame_html(data.tables[name], 'none')}"
                        for name, title in (
                            ("sensitivity_sweeps", "Sensitivity sweeps (exploratory)"),
                            ("ablation_effects", "Ablation effects (exploratory)"),
                            ("sensitivity_thresholds", "Threshold re-scoring"),
                        )
                        if data.has(name)
                    ),
                ]
            ),
        ),
        (
            "Training",
            "\n".join(
                [
                    _figures_html(data, condition, "Training"),
                    "<h3>Training efficiency per seed</h3>",
                    frame_html(training_rows(data, condition), "No learned controllers."),
                ]
            ),
        ),
        ("Statistics", _statistics_html(data, condition)),
        ("Trajectory viewer", _trajectories_html(None if figure_dir is None else Path(figure_dir))),
    ]
    body = [
        f"<h1>Aero-RLMPC results report: {html.escape(data.name)}</h1>",
        f'<p class="note">{html.escape(DISCLAIMER)}</p>',
        f'<p class="note">{html.escape(COUNTS_NOTE)} Condition shown: '
        f"{html.escape(condition)}.</p>",
    ]
    for title, content in sections:
        body.append(f"<h2>{html.escape(title)}</h2>\n{content}")
    if data.report is not None:
        body.append(f"<h2>Full analysis report</h2>\n<pre>{html.escape(data.report)}</pre>")
    return page(f"Aero-RLMPC results report: {data.name}", "\n".join(body))
