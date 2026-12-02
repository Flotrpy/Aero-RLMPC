from __future__ import annotations

import json
import os
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

CHECKPOINT_DIR = "checkpoints"
FINAL_DIR = "final"
MODEL_FILE = "model.zip"
NORMALIZATION_FILE = "vecnormalize.pkl"
STATE_FILE = "state.json"
CURVE_FILE = "learning_curve.csv"
CONFIG_FILE = "config.yaml"

_STEP_PATTERN = re.compile(r"step_(\d+)")


def capture_rng_state() -> dict[str, Any]:
    version, internal, gauss = random.getstate()
    name, keys, position, has_gauss, cached = np.random.get_state()  # noqa: NPY002
    return {
        "python": [version, list(internal), gauss],
        "numpy": [name, keys.tolist(), int(position), int(has_gauss), float(cached)],
        "torch": torch.get_rng_state().tolist(),
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached))  # noqa: NPY002
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))


@dataclass(frozen=True)
class Checkpoint:
    step: int
    path: Path

    @property
    def model_path(self) -> Path:
        return self.path / MODEL_FILE

    @property
    def normalization_path(self) -> Path:
        return self.path / NORMALIZATION_FILE

    @property
    def state_path(self) -> Path:
        return self.path / STATE_FILE


def checkpoint_name(step: int) -> str:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be a non-negative integer, got {step!r}")
    return f"step_{step:012d}"


def save_checkpoint(
    model: PPO, vec_normalize: VecNormalize, run_dir: str | os.PathLike[str], step: int
) -> Checkpoint:
    root = Path(run_dir) / CHECKPOINT_DIR
    target = root / checkpoint_name(step)
    staging = root / f"{target.name}.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    model.save(staging / MODEL_FILE)
    vec_normalize.save(os.fspath(staging / NORMALIZATION_FILE))
    with open(staging / STATE_FILE, "w", encoding="utf-8", newline="") as handle:
        json.dump({"num_timesteps": step, "rng": capture_rng_state()}, handle)
    if target.exists():
        shutil.rmtree(target)
    os.replace(staging, target)
    return Checkpoint(step, target)


def list_checkpoints(run_dir: str | os.PathLike[str]) -> list[Checkpoint]:
    root = Path(run_dir) / CHECKPOINT_DIR
    if not root.is_dir():
        return []
    found = []
    for entry in root.iterdir():
        match = _STEP_PATTERN.fullmatch(entry.name)
        if match and entry.is_dir():
            found.append(Checkpoint(int(match.group(1)), entry))
    return sorted(found, key=lambda checkpoint: checkpoint.step)


def latest_checkpoint(run_dir: str | os.PathLike[str]) -> Checkpoint | None:
    checkpoints = list_checkpoints(run_dir)
    return checkpoints[-1] if checkpoints else None


def load_checkpoint_state(checkpoint: Checkpoint) -> dict[str, Any]:
    with open(checkpoint.state_path, encoding="utf-8") as handle:
        state: dict[str, Any] = json.load(handle)
    return state


def save_final(
    model: PPO, vec_normalize: VecNormalize, run_dir: str | os.PathLike[str]
) -> Checkpoint:
    target = Path(run_dir) / FINAL_DIR
    target.mkdir(parents=True, exist_ok=True)
    model.save(target / MODEL_FILE)
    vec_normalize.save(os.fspath(target / NORMALIZATION_FILE))
    return Checkpoint(int(model.num_timesteps), target)
