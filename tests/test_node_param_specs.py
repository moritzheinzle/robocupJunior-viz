"""Every registered vision node declares a consistent, JSON-serialisable params_spec."""

from __future__ import annotations

import json

import pytest

import rcj_sim.vision.nodes  # noqa: F401  (registers nodes)
from rcj_sim.vision.registry import NODE_REGISTRY, validate_params_spec

OPS = sorted(NODE_REGISTRY)


def test_registry_not_empty() -> None:
    assert len(OPS) >= 40


@pytest.mark.parametrize("op", OPS)
def test_spec_matches_defaults(op: str) -> None:
    node = NODE_REGISTRY[op]
    assert validate_params_spec(op, node.default_params, node.params_spec) == []
    assert set(node.params_spec) == set(node.default_params)


@pytest.mark.parametrize("op", OPS)
def test_spec_is_well_formed_and_json(op: str) -> None:
    spec = NODE_REGISTRY[op].params_spec
    assert json.loads(json.dumps(spec)) == spec
    for key, sp in spec.items():
        assert sp["type"] in {"int", "float", "bool", "enum", "str"}, key
        if sp["type"] in {"int", "float"}:
            assert sp["min"] < sp["max"] and sp["step"] > 0, key
        if sp["type"] == "enum":
            assert sp["options"], key


def test_validator_catches_problems() -> None:
    from rcj_sim.vision.registry import enum_param, int_param

    assert validate_params_spec("x", {"a": 1}, {}) != []
    assert validate_params_spec("x", {}, {"a": int_param(0, 1)}) != []
    assert validate_params_spec("x", {"a": 5}, {"a": int_param(0, 1)}) != []
    assert validate_params_spec("x", {"a": 2}, {"a": enum_param(["p", "q"])}) != []
