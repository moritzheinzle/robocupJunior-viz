"""Allowlisted file path resolution for API calls that read or write files given by the client."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


class PathNotAllowed(ValueError):
    pass


def resolve_allowed(path: str, roots: Iterable[Path], *, base: Path | None = None) -> Path:
    """Resolve ``path`` (relative paths against ``base`` or the first root) and require it to lie inside one of
    ``roots`` after symlink resolution. Raises :class:`PathNotAllowed` otherwise."""
    root_list = [Path(r).resolve() for r in roots]
    if not root_list:
        raise PathNotAllowed("no allowed roots configured")
    if not path.strip() or "\x00" in path:
        raise PathNotAllowed("empty or invalid path")
    p = Path(path.strip()).expanduser()
    if not p.is_absolute():
        p = (base or root_list[0]) / p
    resolved = p.resolve()
    for r in root_list:
        if resolved == r or resolved.is_relative_to(r):
            return resolved
    raise PathNotAllowed(f"path {path!r} is outside the allowed directories")
