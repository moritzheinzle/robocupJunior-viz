"""The multiplexed ``/ws`` endpoint: JSON control messages, topics and binary frame messages.

Incoming messages are parsed through ``schemas.ws.ClientMsg``; outgoing ones are built from its models.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from .auth import AuthGuard
from .engine import Engine
from .h264_encoder import HAVE_H264
from .schemas.ws import (
    CLIENT_MSG,
    ErrorMsg,
    HelloMsg,
    InputBase,
    InputAutoMsg,
    InputBlurMsg,
    InputKeyMsg,
    InputOrbitMsg,
    InputPanMsg,
    InputResetMsg,
    InputZoomMsg,
    PatchMsg,
    PingMsg,
    PongMsg,
    ServerHelloMsg,
    StreamAckMsg,
    StreamKeyframeMsg,
    StreamOkMsg,
    StreamResizeMsg,
    StreamSubMsg,
    StreamUnsubMsg,
    SubMsg,
    TopicMsg,
    UnsubMsg,
)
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

    def send_json(self, msg: BaseModel) -> None:
        with self._lock:
            self._control.append(msg.model_dump_json())
        self.notify()

    def push_topic(self, name: str, data: Any, coalesce: bool = True) -> None:
        msg = TopicMsg(name=name, data=data).model_dump_json()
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


def register_ws(
    app: FastAPI,
    engine: Engine,
    settings: SettingsStore | None = None,
    *,
    auth: AuthGuard | None = None,
) -> None:
    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        if auth is not None and not auth.is_ws_authorized(ws):
            await ws.close(code=4401)
            return
        await ws.accept()
        client = WsClient(asyncio.get_running_loop())
        sender = asyncio.create_task(_sender(ws, client, engine))
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    _handle(engine, client, CLIENT_MSG.validate_json(raw), settings)
                except (ValueError, KeyError, TypeError) as exc:  # ValidationError is a ValueError
                    client.send_json(ErrorMsg(code="bad_message", message=_err_text(exc)))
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


def _handle(engine: Engine, client: WsClient, msg: Any, settings: SettingsStore | None = None) -> None:
    hub = engine.hub
    if isinstance(msg, InputBase) and msg.seq is not None:
        client.input_seq = msg.seq
    if isinstance(msg, HelloMsg):
        client.wants_h264 = bool(msg.caps.get("h264")) and HAVE_H264
        client.send_json(
            ServerHelloMsg(
                version=PROTOCOL_VERSION, server="rcj-sim-web", streams=hub.keys, caps={"jpeg": True, "h264": HAVE_H264}
            )
        )
    elif isinstance(msg, PingMsg):
        client.send_json(PongMsg(id=msg.id, server_time_ms=_now_ms()))
    elif isinstance(msg, StreamSubMsg):
        if msg.key not in hub.keys:
            raise ValueError(f"unknown stream {msg.key!r}")
        sub = hub.subscribe(client, msg.key, msg.w, msg.h, msg.dpr, msg.quality)
        client.sids.add(sub.sid)
        client.send_json(StreamOkMsg(key=msg.key, sid=sub.sid, w=sub.w, h=sub.h))
    elif isinstance(msg, StreamUnsubMsg):
        if hub.unsubscribe(client, msg.sid):
            client.sids.discard(msg.sid)
    elif isinstance(msg, StreamAckMsg):
        hub.ack(client, msg.sid, msg.seq)
    elif isinstance(msg, StreamResizeMsg):
        hub.resize(client, msg.sid, msg.w, msg.h, msg.dpr)
    elif isinstance(msg, StreamKeyframeMsg):
        hub.keyframe(client, msg.sid)
    elif isinstance(msg, SubMsg):
        engine.topics.subscribe(client, msg.topic)
        if msg.topic == "arena.state":
            engine.arena.reset_state_hash()
            engine.wake()
        elif msg.topic == "arena.map":
            engine.arena.reset_map_hash()
            engine.wake()
    elif isinstance(msg, UnsubMsg):
        engine.topics.unsubscribe(client, msg.topic)
    elif isinstance(msg, InputKeyMsg):
        (client.keys.add if msg.down else client.keys.discard)(msg.k.lower())
        engine.input.set_key(msg.k, msg.down)
    elif isinstance(msg, InputBlurMsg):
        for k in list(client.keys):
            engine.input.set_key(k, False)
        client.keys.clear()
    elif isinstance(msg, InputOrbitMsg):
        engine.input.orbit(dyaw=msg.dx * 0.006, dpitch=msg.dy * 0.006)
    elif isinstance(msg, InputPanMsg):
        engine.input.pan(msg.dx, msg.dy)
    elif isinstance(msg, InputZoomMsg):
        engine.input.orbit(zoom=msg.dy)
    elif isinstance(msg, InputAutoMsg):
        if msg.auto is None:
            engine.input.toggle_auto_explore()
        else:
            engine.input.set_auto_explore(msg.auto)
    elif isinstance(msg, InputResetMsg):
        engine.input.reset_robot()
    elif isinstance(msg, PatchMsg):
        if msg.target == "vision.node":
            if msg.tab is None or msg.node is None or msg.key is None:
                raise ValueError("vision.node patch needs tab, node and key")
            tabs = engine.vision.tabs
            if tabs is None:
                raise ValueError("vision tabs are not available")
            tabs.queue_param(msg.tab, msg.node, msg.key, msg.value)  # validated now, applied on the vision worker
            return
        # live slider drags: {t:"patch", path:"arena.sim_speed", value:3}; coalesced, same validation as REST
        if msg.path is None:
            raise ValueError("patch needs a path (or target 'vision.node')")
        if settings is None:
            raise ValueError("settings are not available")
        try:
            settings.queue_patch(msg.path, msg.value)
        except SettingsError as exc:
            raise ValueError(str(exc)) from None
    else:  # unreachable: the union is exhaustive
        raise ValueError(f"unhandled message {msg!r}")


def _err_text(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'message'}: {e['msg']}" for e in exc.errors(include_url=False))
    return str(exc)


def _now_ms() -> float:
    import time

    return time.time() * 1000.0
