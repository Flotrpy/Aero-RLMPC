import copy
from pathlib import Path

import pytest

from aero_rlmpc.utils import (
    ConfigError,
    apply_overrides,
    config_hash,
    deep_merge,
    load_config,
    load_yaml,
    parse_override,
)


class TestLoadYaml:
    def test_reads_mapping(self, tmp_yaml) -> None:
        path = tmp_yaml("a: 1\nb:\n  c: [1, 2]\n")
        assert load_yaml(path) == {"a": 1, "b": {"c": [1, 2]}}

    def test_accepts_str_path(self, tmp_yaml) -> None:
        assert load_yaml(str(tmp_yaml("a: 1"))) == {"a": 1}

    def test_empty_file_is_empty_dict(self, tmp_yaml) -> None:
        assert load_yaml(tmp_yaml("")) == {}

    def test_comment_only_file_is_empty_dict(self, tmp_yaml) -> None:
        assert load_yaml(tmp_yaml("# nothing\n")) == {}

    def test_utf8(self, tmp_yaml) -> None:
        assert load_yaml(tmp_yaml("name: Ünïcode ß\n"))["name"] == "Ünïcode ß"

    @pytest.mark.parametrize("text", ["- 1\n- 2\n", "just a string\n", "42\n"])
    def test_non_mapping_top_level(self, tmp_yaml, text: str) -> None:
        with pytest.raises(ConfigError, match="mapping"):
            load_yaml(tmp_yaml(text))

    def test_missing_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "absent.yaml"
        with pytest.raises(ConfigError, match=r"absent\.yaml") as info:
            load_yaml(missing)
        assert isinstance(info.value.__cause__, FileNotFoundError)

    def test_unreadable_path(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="cannot read") as info:
            load_yaml(tmp_path)
        assert isinstance(info.value.__cause__, OSError)

    def test_invalid_yaml(self, tmp_yaml) -> None:
        with pytest.raises(ConfigError, match="invalid YAML"):
            load_yaml(tmp_yaml("a: [1, 2\n"))

    def test_config_error_is_value_error(self) -> None:
        assert issubclass(ConfigError, ValueError)


class TestDeepMerge:
    def test_nested_merge(self) -> None:
        base = {"a": {"x": 1, "y": 2}, "b": 1}
        override = {"a": {"y": 3, "z": 4}, "c": 5}
        assert deep_merge(base, override) == {"a": {"x": 1, "y": 3, "z": 4}, "b": 1, "c": 5}

    def test_lists_are_replaced(self) -> None:
        assert deep_merge({"a": [1, 2, 3]}, {"a": [9]}) == {"a": [9]}

    def test_scalar_replaces_mapping_and_back(self) -> None:
        assert deep_merge({"a": {"x": 1}}, {"a": 2}) == {"a": 2}
        assert deep_merge({"a": 2}, {"a": {"x": 1}}) == {"a": {"x": 1}}

    def test_inputs_not_mutated(self) -> None:
        base = {"a": {"x": [1]}}
        override = {"a": {"y": {"z": 1}}}
        base_copy, override_copy = copy.deepcopy(base), copy.deepcopy(override)
        deep_merge(base, override)
        assert base == base_copy
        assert override == override_copy

    def test_result_is_deep_copy(self) -> None:
        base = {"a": {"x": [1]}}
        override = {"b": {"y": [2]}}
        merged = deep_merge(base, override)
        merged["a"]["x"].append(99)
        merged["b"]["y"].append(99)
        assert base == {"a": {"x": [1]}}
        assert override == {"b": {"y": [2]}}

    def test_empty_inputs(self) -> None:
        assert deep_merge({}, {}) == {}
        assert deep_merge({"a": 1}, {}) == {"a": 1}
        assert deep_merge({}, {"a": 1}) == {"a": 1}


class TestParseOverride:
    @pytest.mark.parametrize(
        ("item", "expected"),
        [
            ("a=1", (["a"], 1)),
            ("a.b.c=2.5", (["a", "b", "c"], 2.5)),
            ("a=true", (["a"], True)),
            ("a=false", (["a"], False)),
            ("a=null", (["a"], None)),
            ("a=", (["a"], None)),
            ("a=x", (["a"], "x")),
            ("a=[1, 2]", (["a"], [1, 2])),
            ("a={b: 1}", (["a"], {"b": 1})),
            ("a='1'", (["a"], "1")),
            ("a=b=c", (["a"], "b=c")),
        ],
    )
    def test_values(self, item: str, expected: tuple) -> None:
        assert parse_override(item) == expected

    @pytest.mark.parametrize("item", ["novalue", "=1", ".a=1", "a.=1", "a..b=1", " =1", "a. .b=1"])
    def test_invalid_format(self, item: str) -> None:
        with pytest.raises(ConfigError):
            parse_override(item)

    def test_invalid_yaml_value(self) -> None:
        with pytest.raises(ConfigError, match="not valid YAML"):
            parse_override("a=[1, 2")


class TestApplyOverrides:
    def test_sets_existing_and_new_keys(self) -> None:
        config = {"a": {"b": 1}}
        result = apply_overrides(config, ["a.b=2", "a.c=3", "d=x"])
        assert result == {"a": {"b": 2, "c": 3}, "d": "x"}

    def test_creates_intermediate_mappings(self) -> None:
        assert apply_overrides({}, ["a.b.c=1"]) == {"a": {"b": {"c": 1}}}

    def test_does_not_mutate_input(self) -> None:
        config = {"a": {"b": [1]}}
        snapshot = copy.deepcopy(config)
        result = apply_overrides(config, ["a.b=2", "a.c.d=1"])
        result["a"]["b"] = 0
        assert config == snapshot

    def test_non_mapping_intermediate(self) -> None:
        with pytest.raises(ConfigError, match="not a mapping"):
            apply_overrides({"a": 1}, ["a.b=2"])

    def test_later_overrides_win(self) -> None:
        assert apply_overrides({}, ["a=1", "a=2"]) == {"a": 2}

    def test_no_overrides(self) -> None:
        assert apply_overrides({"a": 1}, []) == {"a": 1}

    def test_invalid_item(self) -> None:
        with pytest.raises(ConfigError):
            apply_overrides({}, ["bad"])


class TestLoadConfig:
    def test_single_file(self, tmp_yaml) -> None:
        assert load_config(tmp_yaml("a: 1")) == {"a": 1}

    def test_merge_order_later_wins(self, tmp_yaml) -> None:
        first = tmp_yaml("a: {x: 1, y: 1}\nb: 1\n", "first.yaml")
        second = tmp_yaml("a: {y: 2}\nc: 2\n", "second.yaml")
        assert load_config(first, second) == {"a": {"x": 1, "y": 2}, "b": 1, "c": 2}
        assert load_config(second, first) == {"a": {"x": 1, "y": 1}, "b": 1, "c": 2}

    def test_overrides_applied_after_merge(self, tmp_yaml) -> None:
        first = tmp_yaml("a: {x: 1}\n", "first.yaml")
        second = tmp_yaml("a: {x: 2}\n", "second.yaml")
        result = load_config(first, second, overrides=["a.x=3", "a.y=[1]"])
        assert result == {"a": {"x": 3, "y": [1]}}

    def test_requires_a_path(self) -> None:
        with pytest.raises(ConfigError, match="at least one"):
            load_config()

    def test_missing_file_propagates(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError):
            load_config(tmp_path / "nope.yaml")


class TestConfigHash:
    def test_is_sha256_hex(self) -> None:
        digest = config_hash({"a": 1})
        assert len(digest) == 64
        int(digest, 16)

    def test_key_order_independent(self) -> None:
        first = {"a": 1, "b": {"c": 2, "d": [1, 2]}}
        second = {"b": {"d": [1, 2], "c": 2}, "a": 1}
        assert config_hash(first) == config_hash(second)

    def test_sensitive_to_values_and_keys(self) -> None:
        base = {"a": 1, "b": [1, 2]}
        assert config_hash(base) != config_hash({"a": 2, "b": [1, 2]})
        assert config_hash(base) != config_hash({"a": 1, "b": [2, 1]})
        assert config_hash(base) != config_hash({"a": 1, "b": [1, 2], "c": 0})
        assert config_hash(base) != config_hash({"a": 1, "B": [1, 2]})

    def test_distinguishes_types(self) -> None:
        assert config_hash({"a": 1}) != config_hash({"a": "1"})
        assert config_hash({"a": 1}) != config_hash({"a": 1.5})

    def test_non_ascii(self) -> None:
        assert config_hash({"ß": "é"}) == config_hash({"ß": "é"})

    def test_stable_value(self) -> None:
        assert config_hash({}) == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"

    @pytest.mark.parametrize("bad", [{"a": object()}, {"a": {1, 2}}, {"a": float("nan")}])
    def test_non_serializable(self, bad: dict) -> None:
        with pytest.raises(ConfigError):
            config_hash(bad)
