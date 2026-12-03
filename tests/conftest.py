from __future__ import annotations

import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest

from aero_rlmpc.controllers.residual import ResidualConfig
from aero_rlmpc.training.config import PPOTrainingConfig
from aero_rlmpc.training.hybrid_config import HybridTrainingConfig


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def tmp_yaml(tmp_path: Path) -> Callable[..., Path]:
    def write(text: str, name: str = "config.yaml") -> Path:
        path = tmp_path / name
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    return write


@pytest.fixture
def tiny_config() -> PPOTrainingConfig:
    return PPOTrainingConfig(
        n_steps=32,
        batch_size=16,
        n_epochs=1,
        net_arch_pi=(8,),
        net_arch_vf=(8,),
        total_timesteps=64,
        checkpoint_freq=32,
        eval_freq=32,
        eval_episodes=1,
        train_split="calm_nominal",
        validation_split="calm_nominal",
    )


@pytest.fixture
def tiny_hybrid_config(tiny_config: PPOTrainingConfig) -> HybridTrainingConfig:
    return HybridTrainingConfig(tiny_config, ResidualConfig())
