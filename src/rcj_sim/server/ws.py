"""The multiplexed ``/ws`` endpoint: JSON control messages, topics and binary frame messages.

P0.5 formalizes the message schemas; for now messages are plain dicts validated by hand.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections import deque
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .engine import Engine
from .settings import SettingsError, SettingsStore

log = logging.getLogger(__name__)

PROTOCOL_VERSION = 1


class WsClient:
    """Per-connection state shared between the asyncio handler and engine/encoder threads."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.event = asyncio.Event()
        self.input_seq = 0
        self.keys: set[str] = set()
        self.sids: set[int] = set()
        self._lock = threading.Lock()
        self._control: deque[str] = deque()
        self._topics: dict[str, str] = {}  # latest-wins per topic
        self.closed = False

    def notify(self) -> None:
        if self.closed:
            return
        try:
            self.loop.call_soon_threadsafe(self.event.set)
        except RuntimeError:  # loop closed
            self.closed = True

    def send_json(self, obj: dict[str, Any]) -> None:
        with self._lock:
            self._control.append(json.dumps(obj, separators=(",", ":")))
        self.notify()

    def push_topic(self, name: str, data: Any, coalesce: bool = True) -> None:
        msg = json.dumps({"t": "topic", "name": name, "data": data}, separators=(",", ":"))
        with self._lock:
            if coalesce:
                self._topics[name] = msg
            else:  # event streams (job deltas, log lines): never drop
                self._control.append(msg)
        self.notify()

    def drain_text(self) -> list[str]:
        with self._lock:
            out = list(self._control)
            self._control.clear()
            out.extend(self._topics.values())
            self._topics.clear()
        return out


def _num(msg: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = msg.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"'{key}' must be a number")
    return float(v)


def _int(msg: dict[str, Any], key: str, default: int | None = None) -> int:
    v = msg.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"'{key}' must be an integer")
    return int(v)


def register_ws(app: FastAPI, engine: Engine, settings: SettingsStore | None = None) -> None:
    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        client = WsClient(asyncio.get_running_loop())
        sender = asyncio.create_task(_sender(ws, client, engine))
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                    if not isinstance(msg, dict) or not isinstance(msg.get("t"), str):
                        raise ValueError("message must be an object with a string 't'")
                    _handle(engine, client, msg, settings)
                except (ValueError, KeyError, TypeError) as exc:
                    client.send_json({"t": "error", "code": "bad_message", "message": str(exc)})
        except WebSocketDisconnect:
            pass
        except RuntimeError:  # receive after close
            pass
        finally:
            client.closed = True
            sender.cancel()
            engine.hub.unsubscribe_client(client)
            engine.topics.unsubscribe_client(client)
            for k in list(client.keys):  # never leave the robot driving after a disconnect
                engine.input.set_key(k, False)
            client.keys.clear()
            engine.wake()


async def _sender(ws: WebSocket, client: WsClient, engine: Engine) -> None:
    try:
        while True:
            await client.event.wait()
            client.event.clear()
            for text in client.drain_text():
                await ws.send_text(text)
            for frame in engine.hub.take_ready(client):
                await ws.send_bytes(frame)
    except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
        pass


def _handle(engine: Engine, client: WsClient, msg: dict[str, Any], settings: SettingsStore | None = None) -> None:
    t = msg["t"]
    hub = engine.hub
    if "seq" in msg and isinstance(msg["seq"], int):
        client.input_seq = msg["seq"]
    if t == "hello":
        client.send_json(
            {
                "t": "hello",
                "version": PROTOCOL_VERSION,
                "server": "rcj-sim-web",
                "streams": hub.keys,
                "caps": {"jpeg": True, "h264": False},
            }
        )
    elif t == "ping":
        client.send_json({"t": "pong", "id": msg.get("id"), "server_time_ms": _now_ms()})
    elif t == "stream.sub":
        key = msg.get("key")
        if key not in hub.keys:
            raise ValueError(f"unknown stream {key!r}")
        sub = hub.subscribe(
            client, key, _int(msg, "w", 640), _int(msg, "h", 480), _num(msg, "dpr", 1.0), msg.get("quality")
        )
        client.sids.add(sub.sid)
        client.send_json({"t": "stream.ok", "key": key, "sid": sub.sid, "w": sub.w, "h": sub.h})
    elif t == "stream.unsub":
        sid = _int(msg, "sid")
        if hub.unsubscribe(client, sid):
            client.sids.discard(sid)
    elif t == "stream.ack":
        hub.ack(client, _int(msg, "sid"), msg.get("seq"))
    elif t == "stream.resize":
        hub.resize(client, _int(msg, "sid"), _int(msg, "w"), _int(msg, "h"), msg.get("dpr"))
    elif t == "stream.keyframe":
        hub.keyframe(client, _int(msg, "sid"))
    elif t == "sub":
        name = msg.get("topic")
        if not isinstance(name, str):
            raise ValueError("'topic' must be a string")
        engine.topics.subscribe(client, name)
        if name == "arena.state":
            engine.arena.reset_state_hash()
            engine.wake()
    elif t == "unsub":
        name = msg.get("topic")
        if not isinstance(name, str):
            raise ValueError("'topic' must be a string")
        engine.topics.unsubscribe(client, name)
    elif t == "input.key":
        k = msg.get("k")
        if not isinstance(k, str) or not k:
            raise ValueError("'k' must be a non-empty string")
        down = bool(msg.get("down"))
        (client.keys.add if down else client.keys.discard)(k.lower())
        engine.input.set_key(k, down)
    elif t == "input.blur":
        for k in list(client.keys):
            engine.input.set_key(k, False)
        client.keys.clear()
    elif t == "input.orbit":
        engine.input.orbit(dyaw=_num(msg, "dx") * 0.006, dpitch=_num(msg, "dy") * 0.006)
    elif t == "input.pan":
        engine.input.pan(_num(msg, "dx"), _num(msg, "dy"))
    elif t == "input.zoom":
        # dy: wheel notches, positive = zoom in (GLFW scroll convention)
        engine.input.orbit(zoom=_num(msg, "dy"))
    elif t == "patch":
        # live slider drags: {t:"patch", path:"arena.sim_speed", value:3}; coalesced, same validation as REST
        path = msg.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError("'path' must be a non-empty string")
        if settings is None:
            raise ValueError("settings are not available")
        try:
            settings.queue_patch(path, msg.get("value"))
        except SettingsError as exc:
            raise ValueError(str(exc)) from None
    else:
        raise ValueError(f"unknown message type {t!r}")


def _now_ms() -> float:
    import time

    return time.time() * 1000.0
