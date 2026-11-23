"""Robot power actions (chunk G3): ``POST /api/robot/power {action, confirm}`` with a server-issued confirmation token.

Flow: the first call (no ``confirm``) only issues a token bound to the exact ``(action, host, ssh user, calib port)``
taken from ``robot.connection``; nothing is sent to the robot. The second call with that token executes. A token

* is single use (consumed by the first attempt to redeem it, whatever the outcome),
* expires 30 s after it was issued,
* is invalidated when the action differs, when the host/user/port it was bound to changed, or when any
  ``robot.connection`` setting changes,
* is compared in constant time (``hmac.compare_digest``) against every pending token,
* is never logged and never part of an error message.

The action is a fixed enum (reboot, shutdown, restart_stream). Execution mirrors the old ``send_cm5_system_action``:
HTTP ``POST /system {"action": ...}`` to the calibration server when its link is connected; for reboot/shutdown over
SSH (``sudo -n reboot`` / ``sudo -n poweroff``) when that is not connected or fails. It holds the SSH lock, so it can
never overlap a deploy or a streamer action.
"""

from __future__ import annotations

import hmac
import logging
import secrets
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import get_args

from ..hardware.cm5_transport import resolve_ssh_host
from ..hardware.robot_config import InvalidRobotConfig, ssh_target, validate_host
from .robot_service import RobotService
from .schemas.robot import PowerAction, PowerResponse
from .settings import AppSettings

log = logging.getLogger(__name__)

ACTIONS: tuple[str, ...] = get_args(PowerAction)
TOKEN_TTL_S = 30.0
MAX_PENDING = 8
HTTP_TIMEOUT_S = 3.0
SSH_TIMEOUT_S = 10.0
SSH_COMMANDS = {"reboot": "sudo -n reboot", "shutdown": "sudo -n poweroff"}


def went_down_during_command(returncode: int, stderr: str) -> bool:
    """ssh exit 255 after an established session was closed. "Connection closed by <ip>" is a failed login and does not count."""
    return returncode == 255 and "closed by remote host" in stderr


class PowerDenied(Exception):
    """Missing, wrong, reused, expired or mismatched confirmation token (HTTP 403; the reason is not revealed)."""


class PowerFailed(RuntimeError):
    """The action could not be delivered to the robot (HTTP 502)."""


@dataclass(frozen=True)
class Binding:
    action: str
    host: str
    ssh_user: str
    calib_port: int


@dataclass
class _Pending:
    token: bytes
    binding: Binding
    expires: float


class TokenGate:
    """Single-use, short-lived, binding-checked tokens. ``clock`` is injectable for tests (monotonic seconds)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, ttl_s: float = TOKEN_TTL_S) -> None:
        self.clock = clock
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._pending: list[_Pending] = []

    def issue(self, binding: Binding) -> str:
        token = secrets.token_urlsafe(32)
        now = self.clock()
        with self._lock:
            self._pending = [p for p in self._pending if p.expires > now][-(MAX_PENDING - 1) :]
            self._pending.append(_Pending(token.encode(), binding, now + self.ttl_s))
        return token

    def redeem(self, supplied: str, binding: Binding) -> None:
        """Consume ``supplied`` (always, if it exists) and raise :class:`PowerDenied` unless it is valid for ``binding``."""
        probe = supplied.encode("utf-8", "replace")
        now = self.clock()
        with self._lock:
            match: _Pending | None = None
            for p in self._pending:  # no early exit: every pending token is compared
                if hmac.compare_digest(p.token, probe):
                    match = p
            if match is not None:
                self._pending.remove(match)
            self._pending = [p for p in self._pending if p.expires > now]
        if match is None or match.expires <= now or match.binding != binding:
            raise PowerDenied()

    def invalidate_all(self) -> None:
        with self._lock:
            self._pending.clear()

    def pending(self) -> int:
        with self._lock:
            return len(self._pending)


class PowerService:
    def __init__(self, robot: RobotService, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.robot = robot
        self.gate = TokenGate(clock)
        robot.settings.add_listener(self._on_settings)

    def _on_settings(self, _new: AppSettings, _old: AppSettings, paths: list[str]) -> None:
        if any(p.startswith("robot.connection") for p in paths):
            self.gate.invalidate_all()

    def _binding(self, action: str) -> Binding:
        if action not in ACTIONS:  # the request model already restricts this; defence in depth
            raise PowerDenied()
        conn = self.robot.settings.get().robot.connection
        host = validate_host(conn.host, allow_empty=False)  # InvalidRobotConfig: no robot configured
        return Binding(action, host, conn.ssh_user, conn.calib_port)

    def request(self, action: str, confirm: str | None) -> PowerResponse:
        """Issue a token (``confirm`` is None) or redeem one and execute. Raises InvalidRobotConfig, PowerDenied,
        RobotBusy, PowerFailed."""
        b = self._binding(action)
        if confirm is None:
            token = self.gate.issue(b)
            return PowerResponse(
                status="confirm_required", action=action, host=b.host, token=token, expires_in_s=self.gate.ttl_s,
                message=f"Send the same action with this token within {self.gate.ttl_s:.0f} s to {action.replace('_', ' ')} {b.host}.",
            )
        self.robot.acquire_ssh()  # RobotBusy before the token is spent
        try:
            self.gate.redeem(confirm, b)
            via, message = self._execute(b)
        finally:
            self.robot.release_ssh()
        log.info("robot power action %s executed via %s", action, via)  # never the token
        return PowerResponse(status="done", action=action, host=b.host, via=via, message=message)

    # -- execution (only reached with a valid token) -------------------------------------------------------------

    def _execute(self, b: Binding) -> tuple[str, str]:
        http_error = ""
        if self.robot.link.status()["calib"].state == "connected":
            client = self.robot.http_factory()
            try:
                client.post_json(resolve_ssh_host(b.host), b.calib_port, "/system", {"action": b.action}, timeout=HTTP_TIMEOUT_S)
                return "http", f"Sent '{b.action}' to the calibration server."
            except Exception as exc:  # noqa: BLE001
                http_error = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
        cmd = SSH_COMMANDS.get(b.action)
        if cmd is None:  # restart_stream is an HTTP-only action
            raise PowerFailed(
                f"'{b.action}' needs the calibration server link: " + (http_error or "connect the calib endpoint first")
            )
        try:
            res = self.robot.ssh_transport(ssh_target(b.host, b.ssh_user), cmd, timeout=SSH_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise PowerFailed(f"'{b.action}' over SSH timed out") from None
        except (OSError, InvalidRobotConfig) as exc:
            raise PowerFailed(f"'{b.action}' over SSH failed: {exc}") from None
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "").strip()[-200:]
            if went_down_during_command(res.returncode, err):
                return "ssh", f"Sent '{b.action}' via SSH. The robot closed the connection while going down."
            raise PowerFailed(f"'{b.action}' over SSH failed (exit {res.returncode}){': ' + err if err else ''}")
        return "ssh", f"Sent '{b.action}' via SSH ({cmd})."
