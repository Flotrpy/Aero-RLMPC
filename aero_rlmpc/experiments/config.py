from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from aero_rlmpc.atmosphere.density import require_finite
from aero_rlmpc.utils._validation import (
    as_integer,
    as_mapping,
    as_number,
    as_string,
    check_keys,
    validated,
)
from aero_rlmpc.utils.config import ConfigError, config_hash, load_yaml

KIND_PILOT = "pilot"
KIND_MAIN = "main"
KIND_ABLATIONS = "ablations"
KIND_SENSITIVITY = "sensitivity"
KINDS = (KIND_PILOT, KIND_MAIN, KIND_ABLATIONS, KIND_SENSITIVITY)
BUDGET_TARGET = "target"
BUDGETS = (BUDGET_TARGET, "fallback_steps", "fallback_seeds", "fallback_both")
CONTROLLERS = ("baseline", "mpc", "ppo", "hybrid")
LEARNED_CONTROLLERS = ("ppo", "hybrid")
CHECKPOINTS = ("final", "latest")
PILOT_SPLITS = ("validation",)
TEST_SPLITS = ("id_test", "ood_wind", "ood_atmos", "ood_combined", "calm_nominal")
SENSITIVITY_SPLIT = "id_test"
CONTINUOUS_METRICS = (
    "terminal_miss",
    "terminal_speed",
    "rms_position_error",
    "rms_velocity_error",
    "control_effort",
    "control_smoothness",
    "soft_violation_fraction",
)
ESTIMANDS = ("mean", "location", "median")
RESIDUAL_OBSERVATIONS = ("full", "reduced")
RESIDUAL_INITS = ("zero", "default")
TRAINING_FACTORS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "rho_beta": ("hybrid",),
        "residual_observation": ("hybrid",),
        "residual_init": ("hybrid",),
        "horizon": ("mpc", "hybrid"),
        "actuator_lag": CONTROLLERS,
        "learning_rate": LEARNED_CONTROLLERS,
        "clip_range": LEARNED_CONTROLLERS,
        "ent_coef": LEARNED_CONTROLLERS,
        "norm_reward": LEARNED_CONTROLLERS,
    }
)
SWEEP_FACTORS = ("max_thrust", "drag_scale", "density_scale")
NOMINAL_CONDITION = "nominal"
_ZERO_ALLOWED = ("actuator_lag", "ent_coef")

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_EXPERIMENT_KEYS = ("name", "kind", "description", "controllers", "evaluation", "analysis")
_OPTIONAL_KEYS = ("budget", "training", "ablations", "sensitivity", "source")


def _name(where: str, value: object) -> str:
    text = as_string(value, where)
    if not _NAME.fullmatch(text):
        raise ConfigError(f"{where} must match {_NAME.pattern}, got {text!r}")
    return text


def _choice(where: str, value: object, options: Sequence[str]) -> str:
    text = as_string(value, where)
    if text not in options:
        raise ConfigError(f"{where} must be one of {list(options)}, got {text!r}")
    return text


def _list(where: str, value: object) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where} must be a non-empty list, got {value!r}")
    return value


def _unique(where: str, values: Sequence[Any]) -> tuple[Any, ...]:
    if len(set(values)) != len(values):
        raise ConfigError(f"{where} must not repeat values, got {list(values)}")
    return tuple(values)


@dataclass(frozen=True)
class SeedRange:
    start: int
    count: int

    def __post_init__(self) -> None:
        if isinstance(self.start, bool) or not isinstance(self.start, int) or self.start < 0:
            raise ValueError(f"start must be a non-negative integer, got {self.start!r}")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 1:
            raise ValueError(f"count must be a positive integer, got {self.count!r}")

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.start + self.count))


@dataclass(frozen=True)
class Fallback:
    seeds: int
    total_timesteps: int

    def __post_init__(self) -> None:
        for name in ("seeds", "total_timesteps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class TrainingPlan:
    seeds: SeedRange
    total_timesteps: int
    ppo_config: str
    hybrid_config: str
    fallback: Fallback | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.seeds, SeedRange):
            raise TypeError(f"seeds must be a SeedRange, got {type(self.seeds).__name__}")
        if (
            isinstance(self.total_timesteps, bool)
            or not isinstance(self.total_timesteps, int)
            or self.total_timesteps < 1
        ):
            raise ValueError(
                f"total_timesteps must be a positive integer, got {self.total_timesteps!r}"
            )
        for name in ("ppo_config", "hybrid_config"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        if self.fallback is not None:
            if self.fallback.seeds > self.seeds.count:
                raise ValueError(
                    f"fallback seeds {self.fallback.seeds} exceed the {self.seeds.count} seeds"
                )
            if self.fallback.total_timesteps > self.total_timesteps:
                raise ValueError(
                    f"fallback total_timesteps {self.fallback.total_timesteps} exceed "
                    f"{self.total_timesteps}"
                )

    def resolve(self, budget: str) -> tuple[tuple[int, ...], int]:
        if budget == BUDGET_TARGET:
            return self.seeds.seeds, self.total_timesteps
        if self.fallback is None:
            raise ValueError(f"budget {budget!r} needs a fallback section")
        seeds = self.seeds.seeds
        steps = self.total_timesteps
        if budget in ("fallback_seeds", "fallback_both"):
            seeds = seeds[: self.fallback.seeds]
        if budget in ("fallback_steps", "fallback_both"):
            steps = self.fallback.total_timesteps
        return seeds, steps


@dataclass(frozen=True)
class NonInferiority:
    margin: float
    justification: str

    def __post_init__(self) -> None:
        margin = require_finite("margin", self.margin)
        if not 0.0 < margin < 1.0:
            raise ValueError(f"margin must lie in (0, 1), got {margin}")
        object.__setattr__(self, "margin", margin)
        if not isinstance(self.justification, str) or not self.justification.strip():
            raise ValueError("a non-inferiority margin needs a written justification (spec 9.2.6)")


@dataclass(frozen=True)
class AnalysisPlan:
    success_threshold: float = 0.8
    estimands: Mapping[str, str] = field(default_factory=dict)
    non_inferiority: NonInferiority | None = None

    def __post_init__(self) -> None:
        threshold = require_finite("success_threshold", self.success_threshold)
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"success_threshold must lie in (0, 1], got {threshold}")
        object.__setattr__(self, "success_threshold", threshold)
        estimands = dict(self.estimands)
        for metric, estimand in estimands.items():
            if metric not in CONTINUOUS_METRICS:
                raise ValueError(f"unknown metric {metric!r}; expected one of {CONTINUOUS_METRICS}")
            if estimand not in ESTIMANDS:
                raise ValueError(f"estimand for {metric!r} must be one of {ESTIMANDS}")
        object.__setattr__(self, "estimands", MappingProxyType(estimands))

    def estimand(self, metric: str) -> str:
        return self.estimands.get(metric, "mean")


@dataclass(frozen=True)
class EvaluationPlan:
    splits: Mapping[str, int]
    checkpoint: str = "final"

    def __post_init__(self) -> None:
        splits = dict(self.splits)
        if not splits:
            raise ValueError("splits must not be empty")
        for split, episodes in splits.items():
            if not isinstance(split, str) or not split:
                raise ValueError(f"split names must be non-empty strings, got {split!r}")
            if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
                raise ValueError(f"episodes for {split!r} must be a positive integer")
        if self.checkpoint not in CHECKPOINTS:
            raise ValueError(f"checkpoint must be one of {list(CHECKPOINTS)}")
        object.__setattr__(self, "splits", MappingProxyType(splits))


@dataclass(frozen=True)
class SensitivityPlan:
    source: str
    v_soft: tuple[float, ...]
    d_pad: tuple[float, ...]
    max_thrust: tuple[float, ...] = ()
    drag_scale: tuple[float, ...] = ()
    density_scale: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        for name in ("v_soft", "d_pad"):
            levels = tuple(getattr(self, name))
            if not levels:
                raise ValueError(f"{name} must not be empty")
            object.__setattr__(self, name, levels)
        for name in (*SWEEP_FACTORS,):
            levels = tuple(getattr(self, name))
            for level in levels:
                if require_finite(name, level) <= 0.0:
                    raise ValueError(f"{name} levels must be positive, got {level}")
            object.__setattr__(self, name, levels)
        if not any(getattr(self, name) for name in SWEEP_FACTORS):
            raise ValueError(
                "a sensitivity experiment needs at least one T_max, k_D or rho_s sweep"
            )


def _factor_levels(name: str, levels: Sequence[Any]) -> tuple[Any, ...]:
    for level in levels:
        if name == "rho_beta":
            number = require_finite(name, level)
            if not 0.0 < number <= 1.0:
                raise ValueError(f"rho_beta levels must lie in (0, 1], got {level}")
        elif name == "residual_observation":
            _check_option(name, level, RESIDUAL_OBSERVATIONS)
        elif name == "residual_init":
            _check_option(name, level, RESIDUAL_INITS)
        elif name == "horizon":
            if isinstance(level, bool) or not isinstance(level, int) or level < 1:
                raise ValueError(f"horizon levels must be positive integers, got {level!r}")
        elif name == "norm_reward":
            if not isinstance(level, bool):
                raise ValueError(f"norm_reward levels must be booleans, got {level!r}")
        else:
            number = require_finite(name, level)
            if number < 0.0 or (number == 0.0 and name not in _ZERO_ALLOWED):
                raise ValueError(f"{name} levels must be positive, got {level}")
    return _unique(f"ablations.{name}", levels)


def _check_option(name: str, level: object, options: Sequence[str]) -> None:
    if level not in options:
        raise ValueError(f"{name} levels must be one of {list(options)}, got {level!r}")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    kind: str
    description: str
    controllers: tuple[str, ...]
    evaluation: EvaluationPlan
    analysis: AnalysisPlan
    budget: str | None = None
    training: TrainingPlan | None = None
    ablations: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    sensitivity: SensitivityPlan | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ValueError(f"name must match {_NAME.pattern}, got {self.name!r}")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {list(KINDS)}, got {self.kind!r}")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("description must be a non-empty string")
        controllers = tuple(self.controllers)
        if not controllers or any(item not in CONTROLLERS for item in controllers):
            raise ValueError(f"controllers must be a non-empty subset of {list(CONTROLLERS)}")
        object.__setattr__(self, "controllers", _unique("controllers", controllers))
        ablations = {name: tuple(levels) for name, levels in dict(self.ablations).items()}
        object.__setattr__(self, "ablations", MappingProxyType(ablations))
        self._check_kind()
        self._check_budget()
        self._check_ablations()

    def _check_kind(self) -> None:
        splits = tuple(self.evaluation.splits)
        allowed = PILOT_SPLITS if self.kind == KIND_PILOT else TEST_SPLITS
        if any(split not in allowed for split in splits):
            raise ValueError(
                f"a {self.kind} experiment may evaluate only {list(allowed)}, got {list(splits)}"
            )
        if self.analysis.non_inferiority is not None and self.kind != KIND_MAIN:
            raise ValueError("only the main experiment can test H5 with a non-inferiority margin")
        sensitive = self.kind == KIND_SENSITIVITY
        if sensitive != (self.sensitivity is not None):
            raise ValueError(
                "a sensitivity section belongs to, and is required by, kind sensitivity"
            )
        if sensitive:
            if splits != (SENSITIVITY_SPLIT,):
                raise ValueError(f"sensitivity sweeps use only the {SENSITIVITY_SPLIT!r} split")
            if self.ablations:
                raise ValueError("a sensitivity experiment cannot define ablations")
        if self.kind == KIND_ABLATIONS and not self.ablations:
            raise ValueError("an ablations experiment needs at least one ablation grid")
        if self.kind == KIND_MAIN and self.ablations:
            raise ValueError("the main experiment cannot define ablations")

    def _check_budget(self) -> None:
        if self.kind == KIND_SENSITIVITY:
            if self.budget is not None or self.training is not None:
                raise ValueError("a sensitivity experiment evaluates its source runs: no budget")
            return
        if self.training is None or self.budget is None:
            raise ValueError("budget and training are required and the budget has no default")
        if self.budget not in BUDGETS:
            raise ValueError(f"budget must be one of {list(BUDGETS)}, got {self.budget!r}")
        self.training.resolve(self.budget)

    def _check_ablations(self) -> None:
        for name, levels in self.ablations.items():
            if name not in TRAINING_FACTORS:
                raise ValueError(
                    f"unknown ablation {name!r}; expected one of {list(TRAINING_FACTORS)}"
                )
            if not levels:
                raise ValueError(f"ablations.{name} must not be empty")
            _factor_levels(name, levels)
            if not set(TRAINING_FACTORS[name]) & set(self.controllers):
                raise ValueError(
                    f"ablation {name!r} applies to {list(TRAINING_FACTORS[name])}, none selected"
                )

    @property
    def seeds(self) -> tuple[int, ...]:
        if self.training is None or self.budget is None:
            return ()
        return self.training.resolve(self.budget)[0]

    @property
    def total_timesteps(self) -> int | None:
        if self.training is None or self.budget is None:
            return None
        return self.training.resolve(self.budget)[1]

    def to_mapping(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "controllers": list(self.controllers),
            "evaluation": {
                "checkpoint": self.evaluation.checkpoint,
                "splits": dict(self.evaluation.splits),
            },
            "analysis": {
                "success_threshold": self.analysis.success_threshold,
                "estimands": dict(self.analysis.estimands),
                "non_inferiority": (
                    None
                    if self.analysis.non_inferiority is None
                    else {
                        "margin": self.analysis.non_inferiority.margin,
                        "justification": self.analysis.non_inferiority.justification,
                    }
                ),
            },
        }
        if self.training is not None:
            document["budget"] = self.budget
            document["training"] = {
                "seeds": {"start": self.training.seeds.start, "count": self.training.seeds.count},
                "total_timesteps": self.training.total_timesteps,
                "ppo_config": self.training.ppo_config,
                "hybrid_config": self.training.hybrid_config,
                "fallback": (
                    None
                    if self.training.fallback is None
                    else {
                        "seeds": self.training.fallback.seeds,
                        "total_timesteps": self.training.fallback.total_timesteps,
                    }
                ),
            }
        if self.ablations:
            document["ablations"] = {name: list(levels) for name, levels in self.ablations.items()}
        if self.sensitivity is not None:
            sensitivity = self.sensitivity
            document["source"] = sensitivity.source
            document["sensitivity"] = {
                "thresholds": {
                    "v_soft": list(sensitivity.v_soft),
                    "d_pad": list(sensitivity.d_pad),
                },
                **{
                    name: list(getattr(sensitivity, name))
                    for name in SWEEP_FACTORS
                    if getattr(sensitivity, name)
                },
            }
        return document

    @property
    def hash(self) -> str:
        return config_hash(self.to_mapping())


def _number_list(where: str, value: object) -> tuple[float, ...]:
    return tuple(
        as_number(item, f"{where}[{index}]") for index, item in enumerate(_list(where, value))
    )


def _training(raw: object) -> TrainingPlan:
    section = as_mapping(raw, "training")
    check_keys(
        section,
        "training",
        ("seeds", "total_timesteps", "ppo_config", "hybrid_config"),
        ("fallback",),
    )
    seeds = as_mapping(section["seeds"], "training.seeds")
    check_keys(seeds, "training.seeds", ("start", "count"))
    fallback = section.get("fallback")
    if fallback is not None:
        mapping = as_mapping(fallback, "training.fallback")
        check_keys(mapping, "training.fallback", ("seeds", "total_timesteps"))
        fallback = Fallback(
            as_integer(mapping["seeds"], "training.fallback.seeds"),
            as_integer(mapping["total_timesteps"], "training.fallback.total_timesteps"),
        )
    return TrainingPlan(
        seeds=SeedRange(
            as_integer(seeds["start"], "training.seeds.start"),
            as_integer(seeds["count"], "training.seeds.count"),
        ),
        total_timesteps=as_integer(section["total_timesteps"], "training.total_timesteps"),
        ppo_config=as_string(section["ppo_config"], "training.ppo_config"),
        hybrid_config=as_string(section["hybrid_config"], "training.hybrid_config"),
        fallback=fallback,
    )


def _analysis(raw: object) -> AnalysisPlan:
    section = as_mapping(raw, "analysis")
    check_keys(section, "analysis", ("success_threshold",), ("estimands", "non_inferiority"))
    estimands = as_mapping(section.get("estimands", {}), "analysis.estimands")
    margin = section.get("non_inferiority")
    if margin is not None:
        mapping = as_mapping(margin, "analysis.non_inferiority")
        check_keys(mapping, "analysis.non_inferiority", ("margin", "justification"))
        margin = NonInferiority(
            as_number(mapping["margin"], "analysis.non_inferiority.margin"),
            as_string(mapping["justification"], "analysis.non_inferiority.justification"),
        )
    return AnalysisPlan(
        success_threshold=as_number(section["success_threshold"], "analysis.success_threshold"),
        estimands={
            str(metric): as_string(value, f"analysis.estimands.{metric}")
            for metric, value in estimands.items()
        },
        non_inferiority=margin,
    )


def _evaluation(raw: object) -> EvaluationPlan:
    section = as_mapping(raw, "evaluation")
    check_keys(section, "evaluation", ("splits",), ("checkpoint",))
    splits = as_mapping(section["splits"], "evaluation.splits")
    return EvaluationPlan(
        splits={
            str(split): as_integer(episodes, f"evaluation.splits.{split}")
            for split, episodes in splits.items()
        },
        checkpoint=as_string(section.get("checkpoint", "final"), "evaluation.checkpoint"),
    )


def _ablations(raw: object) -> dict[str, tuple[Any, ...]]:
    section = as_mapping(raw, "ablations")
    return {
        str(name): tuple(_list(f"ablations.{name}", levels)) for name, levels in section.items()
    }


def _sensitivity(raw: object, source: object) -> SensitivityPlan:
    section = as_mapping(raw, "sensitivity")
    check_keys(section, "sensitivity", ("thresholds",), SWEEP_FACTORS)
    thresholds = as_mapping(section["thresholds"], "sensitivity.thresholds")
    check_keys(thresholds, "sensitivity.thresholds", ("v_soft", "d_pad"))
    return SensitivityPlan(
        source=_name("source", source),
        v_soft=_number_list("sensitivity.thresholds.v_soft", thresholds["v_soft"]),
        d_pad=_number_list("sensitivity.thresholds.d_pad", thresholds["d_pad"]),
        **{
            name: _number_list(f"sensitivity.{name}", section[name])
            for name in SWEEP_FACTORS
            if name in section
        },
    )


def experiment_config_from_config(
    mapping: Mapping[str, Any], name: str = "experiment"
) -> ExperimentConfig:
    def build() -> ExperimentConfig:
        section = as_mapping(mapping, "experiment")
        check_keys(section, "experiment", _EXPERIMENT_KEYS, _OPTIONAL_KEYS)
        kind = _choice("experiment.kind", section["kind"], KINDS)
        has_source = "source" in section
        if has_source != (kind == KIND_SENSITIVITY):
            raise ConfigError("'source' belongs to, and is required by, kind sensitivity")
        sensitivity = None
        if has_source:
            if "sensitivity" not in section:
                raise ConfigError("kind sensitivity needs a 'sensitivity' section")
            sensitivity = _sensitivity(section["sensitivity"], section["source"])
        elif "sensitivity" in section:
            raise ConfigError("a 'sensitivity' section belongs to kind sensitivity")
        controllers = tuple(
            _choice(f"experiment.controllers[{index}]", item, CONTROLLERS)
            for index, item in enumerate(_list("experiment.controllers", section["controllers"]))
        )
        return ExperimentConfig(
            name=_name("experiment.name", section["name"]),
            kind=kind,
            description=as_string(section["description"], "experiment.description"),
            controllers=controllers,
            evaluation=_evaluation(section["evaluation"]),
            analysis=_analysis(section["analysis"]),
            budget=(
                None
                if "budget" not in section
                else _choice("experiment.budget", section["budget"], BUDGETS)
            ),
            training=None if "training" not in section else _training(section["training"]),
            ablations=_ablations(section["ablations"]) if "ablations" in section else {},
            sensitivity=sensitivity,
        )

    return validated(name, build)


def load_experiment_config(path: str | os.PathLike[str]) -> ExperimentConfig:
    section = as_mapping(load_yaml(path).get("experiment"), "'experiment'")
    return experiment_config_from_config(section, name=os.fspath(path))


def check_against_splits(config: ExperimentConfig, splits: Mapping[str, range]) -> None:
    for split, episodes in config.evaluation.splits.items():
        if split not in splits:
            raise ConfigError(f"split {split!r} is not defined; available: {sorted(splits)}")
        if episodes > len(splits[split]):
            raise ConfigError(
                f"split {split!r} has {len(splits[split])} episode seeds, {episodes} requested"
            )
