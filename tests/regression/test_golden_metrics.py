"""Fixed-seed C1 and C2 rollouts must reproduce the stored golden metrics.

The golden file is a regression reference for the simulator and the two model-based controllers,
not a result of the study. Update it only when a deliberate change to the dynamics, the
environment or a controller alters the rollouts, and say so in the commit message:

    python tests/regression/test_golden_metrics.py --update
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from aero_rlmpc.controllers import BaselineController, load_baseline_gains, load_mpc_controller
from aero_rlmpc.dynamics import load_vehicle_params
from aero_rlmpc.envs import default_config_dir, load_env_config
from aero_rlmpc.evaluation.runner import EvaluationSpec, evaluate, records_to_frame, split_seeds

GOLDEN = Path(__file__).with_name("golden_metrics.json")
SPLITS = ("calm_nominal", "id_test")
EPISODES = 2
METRICS = (
    "terminal_miss",
    "terminal_speed",
    "rms_position_error",
    "rms_velocity_error",
    "control_effort",
    "control_smoothness",
)
# C1 is plain NumPy arithmetic. C2 solves a QP with Clarabel, whose solution depends on the
# platform and library versions at the solver tolerance, so its tolerances are looser.
TOLERANCE = {"baseline": (1e-6, 1e-9, 0), "mpc": (1e-3, 1e-6, 2)}


def factory(name: str, root: Path):
    if name == "mpc":
        return lambda: load_mpc_controller(root)
    return lambda: BaselineController.from_config(
        load_baseline_gains(root / "controllers" / "baseline.yaml"),
        load_env_config(root / "env" / "default.yaml"),
        load_vehicle_params(root / "env" / "vehicle.yaml"),
    )


def rollouts(name: str, split: str) -> list[dict[str, Any]]:
    root = default_config_dir()
    seeds = split_seeds(split, EPISODES, root)
    frame = records_to_frame(
        evaluate(factory(name, root), EvaluationSpec(name, split, seeds), root)
    )
    keep = ["episode_seed", "success", "failure_category", "steps", *METRICS]
    return json.loads(frame[keep].to_json(orient="records"))


def golden() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_golden_file_covers_every_controller_split_and_episode() -> None:
    document = golden()
    assert set(document["rollouts"]) == set(TOLERANCE)
    for table in document["rollouts"].values():
        assert set(table) == set(SPLITS)
        assert all(len(episodes) == EPISODES for episodes in table.values())


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("name", sorted(TOLERANCE))
def test_rollouts_reproduce_the_golden_metrics(name: str, split: str) -> None:
    rtol, atol, step_slack = TOLERANCE[name]
    expected = golden()["rollouts"][name][split]
    actual = rollouts(name, split)
    assert [item["episode_seed"] for item in actual] == [item["episode_seed"] for item in expected]
    for got, want in zip(actual, expected, strict=True):
        assert got["success"] == want["success"], got["episode_seed"]
        assert got["failure_category"] == want["failure_category"], got["episode_seed"]
        assert abs(got["steps"] - want["steps"]) <= step_slack, got["episode_seed"]
        for metric in METRICS:
            assert got[metric] == pytest.approx(want[metric], rel=rtol, abs=atol), (
                got["episode_seed"],
                metric,
            )


def update() -> None:
    document = {
        "description": (
            "Regression reference: fixed-seed C1 and C2 rollouts on the shipped configs. "
            "Not experiment results."
        ),
        "episodes_per_split": EPISODES,
        "rollouts": {
            name: {split: rollouts(name, split) for split in SPLITS} for name in sorted(TOLERANCE)
        },
    }
    text = json.dumps(document, indent=2, allow_nan=False) + "\n"
    GOLDEN.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {GOLDEN}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--update"]:
        raise SystemExit("usage: python tests/regression/test_golden_metrics.py --update")
    update()
