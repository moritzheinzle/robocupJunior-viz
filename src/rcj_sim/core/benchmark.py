"""Benchmark scoring: lighting presets and the pure aggregation of eval results (no GL here).

A *cell* is one pipeline on one maze under one lighting preset. Everything is derived from the data of
``maze_evaluator._score_victims`` (``victim_matches`` plus the tp/fp/fn counts), no second scoring exists.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

from ..render.pbr_renderer import LightingSettings
from .maze_evaluator import EvalResult


def _lit(exposure: float, intensity: float, kelvin: float) -> LightingSettings:
    ls = LightingSettings()
    ls.exposure = exposure
    for light in ls.overhead_lights:
        light.intensity = intensity
        light.kelvin = kelvin
    return ls


# id -> (name, description, factory). Built from the engine defaults, independent of the live lighting settings.
LIGHTING_PRESETS: dict[str, tuple[str, str, Callable[[], LightingSettings]]] = {
    "default": ("Default", "Engine defaults, 5200 K", lambda: LightingSettings()),
    "dim": ("Dim", "Half light, lower exposure", lambda: _lit(0.8, 1.6, 5200.0)),
    "bright": ("Bright", "Strong light, high exposure", lambda: _lit(1.5, 5.0, 5600.0)),
    "warm": ("Warm", "Tungsten-like 3000 K", lambda: _lit(1.15, 3.2, 3000.0)),
}


def lighting_for(preset_id: str) -> LightingSettings:
    return LIGHTING_PRESETS[preset_id][2]()


def cell_from_result(res: EvalResult, maze: str, lighting: str) -> dict[str, Any]:
    victims: list[dict[str, Any]] = []
    sub_correct = sub_matched = 0
    for i, m in enumerate(m for m in res.victim_matches if m["status"] not in ("FALSE_POS", "IGNORED")):
        found = m["status"] == "MATCH"
        if found and m.get("gt_type") == "cognitive" and m.get("sub_ok") is not None:
            sub_matched += 1
            sub_correct += 1 if m["sub_ok"] else 0
        victims.append({
            "index": i,
            "gt": m["gt"],
            "type": m.get("gt_type", ""),
            "found": found,
            "detected": m["detected"],
            "time_s": float(m.get("sim_time_s") or 0.0) if found else None,
            "sub_ok": m.get("sub_ok") if found else None,
        })
    times = [v["time_s"] for v in victims if v["found"]]
    found_n = len(times)
    expected = res.victims_expected
    return {
        "pipeline": res.combo_name,
        "maze": maze,
        "lighting": lighting,
        "tp": res.tp,
        "fp": res.fp,
        "fn": res.fn,
        "expected": expected,
        "precision": res.precision,
        "recall": res.recall,
        "f1": res.f1,
        "sub_correct": sub_correct,
        "sub_matched": sub_matched,
        "sub_accuracy": (sub_correct / sub_matched) if sub_matched else None,
        "found": found_n,
        "found_rate": (found_n / expected) if expected else None,
        "mean_time_found_s": (sum(times) / found_n) if found_n else None,
        "never_found": expected - found_n,
        "vision_ms": res.avg_vision_ms,
        "sim_time_s": res.sim_time_s,
        "map_pct": res.coverage_pct,
        "victims": victims,
    }


def _stat(xs: list[float]) -> dict[str, Any]:
    if not xs:
        return {"mean": None, "std": None, "n": 0}
    mean = sum(xs) / len(xs)
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / len(xs))  # population spread across cells
    return {"mean": mean, "std": std, "n": len(xs)}


def aggregate(cells: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-pipeline leaderboard sorted by mean F1 (then fewer false positives, then faster vision).

    Sub-state accuracy, found rate and time to find are pooled over victims (not averaged per cell): never-found
    victims are counted in ``never_found`` and excluded from the mean time, which is over found victims only.
    """
    by: dict[str, list[dict[str, Any]]] = {}
    for c in cells:
        by.setdefault(c["pipeline"], []).append(c)
    out: list[dict[str, Any]] = []
    for name, cs in by.items():
        sub_matched = sum(c["sub_matched"] for c in cs)
        expected = sum(c["expected"] for c in cs)
        found = sum(c["found"] for c in cs)
        times = [v["time_s"] for c in cs for v in c["victims"] if v["found"]]
        out.append({
            "pipeline": name,
            "cells": len(cs),
            "f1": _stat([c["f1"] for c in cs]),
            "vision_ms": _stat([c["vision_ms"] for c in cs]),
            "tp": sum(c["tp"] for c in cs),
            "fp": sum(c["fp"] for c in cs),
            "fn": sum(c["fn"] for c in cs),
            "sub_accuracy": (sum(c["sub_correct"] for c in cs) / sub_matched) if sub_matched else None,
            "sub_matched": sub_matched,
            "found_rate": (found / expected) if expected else None,
            "found": found,
            "expected": expected,
            "never_found": expected - found,
            "mean_time_found_s": (sum(times) / len(times)) if times else None,
        })
    out.sort(key=lambda a: (-(a["f1"]["mean"] or 0.0), a["fp"], a["vision_ms"]["mean"] or 0.0))
    return out
