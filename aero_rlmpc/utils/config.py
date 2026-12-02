from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {os.fspath(path)}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config file {os.fspath(path)}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {os.fspath(path)}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"top level of {os.fspath(path)} must be a mapping, got {type(data).__name__}"
        )
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = {key: copy.deepcopy(value) for key, value in base.items()}
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_override(item: str) -> tuple[list[str], Any]:
    key, separator, raw = item.partition("=")
    if not separator:
        raise ConfigError(f"override must have the form key.path=value, got {item!r}")
    path = key.strip().split(".")
    if not key.strip() or any(not segment.strip() for segment in path):
        raise ConfigError(f"override has an empty key or path segment: {item!r}")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"override value is not valid YAML: {item!r}") from exc
    return [segment.strip() for segment in path], value


def apply_overrides(config: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    result = copy.deepcopy(dict(config))
    for item in overrides:
        path, value = parse_override(item)
        node = result
        for depth, segment in enumerate(path[:-1]):
            child = node.setdefault(segment, {})
            if not isinstance(child, dict):
                where = ".".join(path[: depth + 1])
                raise ConfigError(f"cannot override {item!r}: {where} is not a mapping")
            node = child
        node[path[-1]] = value
    return result


def load_config(*paths: str | os.PathLike[str], overrides: Iterable[str] = ()) -> dict[str, Any]:
    if not paths:
        raise ConfigError("at least one config path is required")
    merged: dict[str, Any] = {}
    for path in paths:
        merged = deep_merge(merged, load_yaml(path))
    return apply_overrides(merged, overrides)


def config_hash(config: Mapping[str, Any]) -> str:
    try:
        canonical = json.dumps(
            config, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"config is not JSON-serializable: {exc}") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
