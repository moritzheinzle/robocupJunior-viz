"""Validated robot connection values shared by the settings model, the link pollers and the SSH actions.

The host is attacker-reachable text (it ends up in a URL and on an ``ssh`` command line), so it is validated once
here and re-checked at every use: plain hostnames, SSH config aliases and IPv4 addresses only, never a leading ``-``
(option injection), whitespace or shell metacharacters. Remote paths are always quoted via :func:`remote_path`.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

_HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_USER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9._-]*$")
_DIR_RE = re.compile(r"^(?:~|~/|/)?[A-Za-z0-9._@+/-]*$")
MAX_HOST_LEN = 253


class InvalidRobotConfig(ValueError):
    """A host, user or path that is not safe to hand to ssh/http."""


def validate_host(host: str, *, allow_empty: bool = True) -> str:
    h = str(host).strip()
    if not h:
        if allow_empty:
            return ""
        raise InvalidRobotConfig("no robot host configured")
    if len(h) > MAX_HOST_LEN or not _HOST_RE.match(h):
        raise InvalidRobotConfig(
            "host must be a hostname, SSH alias or IPv4 address (letters, digits, '.', '-', '_'; no spaces, no leading '-')"
        )
    return h


def validate_ssh_user(user: str) -> str:
    u = str(user).strip()
    if u and (len(u) > 64 or not _USER_RE.match(u)):
        raise InvalidRobotConfig("ssh_user may only contain letters, digits, '.', '_', '-' and must not start with '-'")
    return u


def validate_remote_dir(path: str) -> str:
    p = str(path).strip()
    if not p or len(p) > 256 or not _DIR_RE.match(p):
        raise InvalidRobotConfig("remote directory may only contain letters, digits and . _ @ + / - (optionally starting with ~/)")
    return p


def ssh_target(host: str, user: str = "") -> str:
    """``user@host`` for ssh/scp (both validated); never starts with ``-``."""
    h = validate_host(host, allow_empty=False)
    u = validate_ssh_user(user)
    return f"{u}@{h}" if u else h


def remote_path(path: str) -> str:
    """Shell expression for a remote path: quoted, with a leading ``~`` expanded through ``$HOME``."""
    p = validate_remote_dir(path)
    if p == "~":
        return '"$HOME"'
    if p.startswith("~/"):
        rest = p[2:]
        return '"$HOME"/' + shlex.quote(rest) if rest else '"$HOME"'
    return shlex.quote(p)


def scp_dest(path: str) -> str:
    """Destination path for ``scp host:<dest>``: relative to the remote home for ``~/x`` (scp has no ``$HOME``), else as is.

    The validated character set needs no quoting for either the legacy (shell) or the SFTP scp protocol.
    """
    p = validate_remote_dir(path)
    if p == "~":
        return "."
    if p.startswith("~/"):
        return p[2:].rstrip("/") or "."
    return p.rstrip("/") or "/"


@dataclass(frozen=True)
class LinkConfig:
    """Snapshot of ``robot.connection`` (+ calibration board) that the pollers read; never carries UI state."""

    host: str = ""
    vision_port: int = 8090
    calib_port: int = 8766
    board_cols: int = 9
    board_rows: int = 6

    def port(self, endpoint: str) -> int:
        return self.vision_port if endpoint == "vision" else self.calib_port
