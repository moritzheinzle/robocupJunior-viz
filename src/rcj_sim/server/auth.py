"""Token and session-cookie authentication for ``rcj-sim-web`` (``--token`` / ``RCJ_TOKEN``)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import deque
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import JSONResponse

from .schemas.auth import AuthStatus, LoginRequest

SESSION_COOKIE = "rcj_session"
SESSION_TTL_S = 7 * 24 * 3600
_RATE_WINDOW_S = 60.0
_MAX_FAILURES = 5
_PUBLIC_API_PATHS = frozenset({"/api/auth/status", "/api/auth/login", "/api/auth/logout", "/api/meta", "/api/_schema/ws"})


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


def _bearer_token(headers: Any) -> str | None:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


class AuthGuard:
    """Stateless HMAC session-cookie + Bearer token guard with per-IP login rate limiting."""

    def __init__(self, token: str | None, *, ttl_s: int = SESSION_TTL_S) -> None:
        clean = token.strip() if token else ""
        self._token_bytes = clean.encode("utf-8")
        self.enabled = bool(clean)
        self.ttl_s = ttl_s
        # Mix an ephemeral per-process secret with the configured token so restarting or changing tokens invalidates sessions.
        self._key = hashlib.sha256(secrets.token_bytes(32) + self._token_bytes).digest()
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    def verify_token(self, candidate: str) -> bool:
        if not self.enabled or not candidate:
            return False
        return secrets.compare_digest(candidate.encode("utf-8"), self._token_bytes)

    def issue_session(self, now: float | None = None) -> str:
        exp = int((now if now is not None else time.time()) + self.ttl_s)
        payload = str(exp).encode("ascii")
        sig = hmac.new(self._key, payload, hashlib.sha256).hexdigest()
        return f"{exp}.{sig}"

    def verify_session(self, cookie_val: str | None, now: float | None = None) -> bool:
        if not self.enabled or not cookie_val or "." not in cookie_val:
            return False
        exp_str, sig = cookie_val.split(".", 1)
        try:
            exp = int(exp_str)
        except ValueError:
            return False
        cur = now if now is not None else time.time()
        if exp <= cur:
            return False
        expected = hmac.new(self._key, exp_str.encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)

    def is_http_authorized(self, request: Request) -> bool:
        if not self.enabled:
            return True
        if self.verify_session(request.cookies.get(SESSION_COOKIE)):
            return True
        bearer = _bearer_token(request.headers)
        return bool(bearer and self.verify_token(bearer))

    def is_ws_authorized(self, ws: WebSocket) -> bool:
        if not self.enabled:
            return True
        if self.verify_session(ws.cookies.get(SESSION_COOKIE)):
            return True
        bearer = _bearer_token(ws.headers)
        if bearer and self.verify_token(bearer):
            return True
        q_token = ws.query_params.get("token")
        return bool(q_token and self.verify_token(q_token))

    def _prune_locked(self, ip: str, now: float) -> deque[float]:
        dq = self._failures.get(ip)
        if dq is None:
            dq = deque()
            self._failures[ip] = dq
        cutoff = now - _RATE_WINDOW_S
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if not dq:
            self._failures.pop(ip, None)
        return dq

    def check_rate_limit(self, ip: str, now: float | None = None) -> int | None:
        cur = now if now is not None else time.time()
        with self._lock:
            dq = self._prune_locked(ip, cur)
            if len(dq) >= _MAX_FAILURES:
                return max(1, int(_RATE_WINDOW_S - (cur - dq[0]) + 1))
        return None

    def record_failure(self, ip: str, now: float | None = None) -> None:
        cur = now if now is not None else time.time()
        with self._lock:
            dq = self._failures.setdefault(ip, deque())
            cutoff = cur - _RATE_WINDOW_S
            while dq and dq[0] <= cutoff:
                dq.popleft()
            dq.append(cur)

    def clear_failures(self, ip: str) -> None:
        with self._lock:
            self._failures.pop(ip, None)


def register_auth(app: FastAPI, guard: AuthGuard) -> None:
    """Register ``/api/auth/*`` endpoints and the ``/api/*`` auth middleware."""

    @app.middleware("http")
    async def require_auth(request: Request, call_next):
        if guard.enabled and request.method != "OPTIONS":
            path = request.url.path
            if (path == "/api" or path.startswith("/api/")) and path not in _PUBLIC_API_PATHS:
                if not guard.is_http_authorized(request):
                    return JSONResponse({"detail": "Authentication required"}, status_code=401)
        return await call_next(request)

    @app.get("/api/auth/status", response_model=AuthStatus)
    def auth_status(request: Request) -> AuthStatus:
        return AuthStatus(required=guard.enabled, authenticated=guard.is_http_authorized(request))

    @app.post("/api/auth/login", response_model=AuthStatus)
    def auth_login(body: LoginRequest, request: Request, response: Response) -> AuthStatus:
        if not guard.enabled:
            return AuthStatus(required=False, authenticated=True)
        ip = _client_ip(request)
        retry_after = guard.check_rate_limit(ip)
        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed login attempts. Try again in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
        if not guard.verify_token(body.token):
            guard.record_failure(ip)
            raise HTTPException(status_code=401, detail="Invalid token")
        guard.clear_failures(ip)
        response.set_cookie(
            key=SESSION_COOKIE,
            value=guard.issue_session(),
            max_age=guard.ttl_s,
            httponly=True,
            samesite="lax",
            secure=_is_https(request),
            path="/",
        )
        return AuthStatus(required=True, authenticated=True)

    @app.post("/api/auth/logout", response_model=AuthStatus)
    def auth_logout(request: Request, response: Response) -> AuthStatus:
        response.delete_cookie(key=SESSION_COOKIE, path="/", samesite="lax", secure=_is_https(request))
        return AuthStatus(required=guard.enabled, authenticated=not guard.enabled)
