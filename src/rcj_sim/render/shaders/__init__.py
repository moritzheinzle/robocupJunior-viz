"""GLSL shader loader and shared rendering constants."""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path

MAX_OVERHEAD_LIGHTS = 6
SHADOW_MAP_SIZE = 2048
LED_SHADOW_MAP_SIZE = 384

_SHADER_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=32)
def _load_shader_cached(name: str, defines_items: tuple[tuple[str, str], ...]) -> str:
    src = (_SHADER_DIR / name).read_text(encoding="utf-8")
    if not defines_items:
        return src
    lines = src.splitlines(keepends=True)
    header = "".join(f"#define {k} {v}\n" for k, v in defines_items)
    if lines and lines[0].lstrip().startswith("#version"):
        return lines[0] + header + "".join(lines[1:])
    return header + src


def load_shader(name: str, defines: dict[str, int | float | str] | None = None) -> str:
    """Load a GLSL shader file from render/shaders/ with optional #define injections."""
    items = tuple(sorted((str(k), str(v)) for k, v in (defines or {}).items()))
    return _load_shader_cached(name, items)
