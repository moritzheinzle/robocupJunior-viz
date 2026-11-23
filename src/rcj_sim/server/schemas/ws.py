"""WebSocket protocol models: JSON messages (discriminated on ``t``), topic payloads, binary frame header docs.

Spec: docs/WEB_MIGRATION_PLAN.md section 1.5. ``WsSchema`` (served at ``GET /api/_schema/ws``) references every
model here so the OpenAPI generator emits TypeScript types for the WebSocket protocol too.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ..jobs import JobInfo
from .arena import ArenaMap, DetectionMeta
from .data import VictimFrameMeta, VictimLightingMeta, VictimNoiseMeta, VictimPoseMeta
from .robot import RobotFrameMeta, RobotStatus
from .vision import TabList, VisionFrameMeta

# -- client -> server ----------------------------------------------------------------------------


class _Msg(BaseModel):
    model_config = ConfigDict(extra="ignore")


class InputBase(_Msg):
    seq: int | None = None  # client input sequence; echoed back as ``ack_input_seq`` in frame headers


class HelloMsg(_Msg):
    t: Literal["hello"] = "hello"
    client_id: str | None = None
    caps: dict[str, Any] = Field(default_factory=dict)  # e.g. {"h264": false}


class PingMsg(_Msg):
    t: Literal["ping"] = "ping"
    id: Any = None


class SubMsg(_Msg):
    t: Literal["sub"] = "sub"
    topic: str


class UnsubMsg(_Msg):
    t: Literal["unsub"] = "unsub"
    topic: str


class StreamSubMsg(_Msg):
    t: Literal["stream.sub"] = "stream.sub"
    key: str
    w: int = 640
    h: int = 480
    dpr: float = 1.0
    quality: str | None = None  # "low" | "high" | None


class StreamUnsubMsg(_Msg):
    t: Literal["stream.unsub"] = "stream.unsub"
    sid: int


class StreamAckMsg(_Msg):
    t: Literal["stream.ack"] = "stream.ack"
    sid: int
    seq: int | None = None


class StreamResizeMsg(_Msg):
    t: Literal["stream.resize"] = "stream.resize"
    sid: int
    w: int
    h: int
    dpr: float | None = None


class StreamKeyframeMsg(_Msg):
    t: Literal["stream.keyframe"] = "stream.keyframe"
    sid: int


class InputKeyMsg(InputBase):
    t: Literal["input.key"] = "input.key"
    k: str = Field(min_length=1)
    down: bool = False


class InputBlurMsg(InputBase):
    t: Literal["input.blur"] = "input.blur"


class InputOrbitMsg(InputBase):
    t: Literal["input.orbit"] = "input.orbit"
    dx: float = 0.0
    dy: float = 0.0


class InputPanMsg(InputBase):
    t: Literal["input.pan"] = "input.pan"
    dx: float = 0.0
    dy: float = 0.0


class InputZoomMsg(InputBase):
    t: Literal["input.zoom"] = "input.zoom"
    dx: float = 0.0
    dy: float = 0.0  # wheel notches, positive = zoom in


class InputAutoMsg(InputBase):
    t: Literal["input.auto"] = "input.auto"
    auto: bool | None = None  # None toggles auto-explore


class InputResetMsg(InputBase):
    """Stop auto-explore and put the robot (and its map) back at the spawn tile."""

    t: Literal["input.reset"] = "input.reset"


class PatchMsg(_Msg):
    """Live slider drag, coalesced server side.

    Settings: ``{path:"arena.sim_speed", value:3}`` (same validation as REST ``PATCH /api/settings``).
    Vision node param: ``{target:"vision.node", tab:"t1", node:7, key:"min_circularity", value:0.6}`` (validated
    against the node's ``params_spec``; the next ``vision.out:<tab>`` frame carries the result).
    """

    t: Literal["patch"] = "patch"
    path: str | None = Field(None, min_length=1)
    value: Any = None
    target: Literal["vision.node"] | None = None
    tab: str | None = None
    node: int | None = None
    key: str | None = None


ClientMsg = Annotated[
    HelloMsg
    | PingMsg
    | SubMsg
    | UnsubMsg
    | StreamSubMsg
    | StreamUnsubMsg
    | StreamAckMsg
    | StreamResizeMsg
    | StreamKeyframeMsg
    | InputKeyMsg
    | InputBlurMsg
    | InputOrbitMsg
    | InputPanMsg
    | InputZoomMsg
    | InputAutoMsg
    | InputResetMsg
    | PatchMsg,
    Field(discriminator="t"),
]
CLIENT_MSG: TypeAdapter[Any] = TypeAdapter(ClientMsg)

# -- server -> client ----------------------------------------------------------------------------


class ServerHelloMsg(BaseModel):
    t: Literal["hello"] = "hello"
    version: int
    server: str
    streams: list[str]
    caps: dict[str, bool]


class StreamOkMsg(BaseModel):
    t: Literal["stream.ok"] = "stream.ok"
    key: str
    sid: int
    w: int | None = None
    h: int | None = None


class TopicMsg(BaseModel):
    t: Literal["topic"] = "topic"
    name: str
    data: Any


class EventMsg(BaseModel):
    """Out-of-band event; extra fields depend on ``kind`` (see ``SettingsChanged`` / ``RunsChanged``)."""

    model_config = ConfigDict(extra="allow")

    t: Literal["event"] = "event"
    kind: str


class PongMsg(BaseModel):
    t: Literal["pong"] = "pong"
    id: Any = None
    server_time_ms: float


class ErrorMsg(BaseModel):
    t: Literal["error"] = "error"
    code: str
    message: str


ServerMsg = Annotated[
    ServerHelloMsg | StreamOkMsg | TopicMsg | EventMsg | PongMsg | ErrorMsg,
    Field(discriminator="t"),
]

# -- topic payloads (the ``data`` of ``TopicMsg``) -----------------------------------------------


class ArenaPose(BaseModel):
    x: float
    y: float = 0.0
    z: float
    yaw_deg: float


class ArenaNav(BaseModel):
    state: str
    auto: bool
    returning: bool
    finished: bool


class ArenaCoverage(BaseModel):
    visited: int
    total: int
    pct: float


class ArenaVictims(BaseModel):
    mapped: int
    total: int
    signaling: bool
    label: str | None = None
    reported: int
    timer_s: float = 0.0
    blink_on: bool = False


class ArenaSim(BaseModel):
    speed: float = 1.0
    replay_playing: bool = False
    replay_idx: int = 0
    replay_len: int = 0


class ArenaPerf(BaseModel):
    render_ms: float = 0.0
    readback_ms: float = 0.0
    encode_ms: float = 0.0


class ArenaState(BaseModel):
    """Topic ``arena.state`` (<= 20 Hz, only on change)."""

    pose: ArenaPose
    nav: ArenaNav
    tof: dict[str, float]
    coverage: ArenaCoverage
    victims: ArenaVictims
    sim: ArenaSim = Field(default_factory=ArenaSim)
    perf: ArenaPerf = Field(default_factory=ArenaPerf)
    fps: int


class JobsSnapshot(BaseModel):
    type: Literal["snapshot"] = "snapshot"
    jobs: list[JobInfo]


class JobUpdated(BaseModel):
    type: Literal["job.updated"] = "job.updated"
    job: JobInfo


JobsTopic = Annotated[JobsSnapshot | JobUpdated, Field(discriminator="type")]


class JobDetail(BaseModel):
    """Topic ``job:<id>``: free-form live state published by the job (<= 4 Hz)."""

    model_config = ConfigDict(extra="allow")


class JobLogLine(BaseModel):
    seq: int
    t: float
    level: str
    line: str


class JobLog(BaseModel):
    """Topic ``job.log:<id>``: ``reset`` is set on the initial backlog message."""

    id: str
    reset: bool = False
    lines: list[JobLogLine]


class MetricEntry(BaseModel):
    """Topics ``run.metrics:<run_id>`` / ``job.metric:<job_id>``: one metrics.jsonl line (``t`` = epoch s)."""

    model_config = ConfigDict(extra="allow")

    t: float


class SettingsChanged(BaseModel):
    kind: Literal["settings.changed"] = "settings.changed"
    paths: list[str]


class RunsChanged(BaseModel):
    kind: Literal["runs.changed"] = "runs.changed"
    id: str
    op: str


EventPayload = Annotated[SettingsChanged | RunsChanged, Field(discriminator="kind")]

# -- binary frame header (documentation only; packed in streams.py) ------------------------------


class HeaderField(BaseModel):
    offset: int
    name: str
    type: Literal["u8", "u16", "u32", "f64"]
    description: str


class FrameHeader(BaseModel):
    """Layout of the 32-byte little-endian header of binary frame messages (``meta`` JSON and payload follow)."""

    size: int = 32
    fields: list[HeaderField]


FRAME_HEADER = FrameHeader(
    fields=[
        HeaderField(offset=0, name="version", type="u8", description="protocol version, 1"),
        HeaderField(offset=1, name="msg_type", type="u8", description="1 = frame"),
        HeaderField(offset=2, name="sid", type="u16", description="stream id assigned by stream.ok"),
        HeaderField(offset=4, name="frame_seq", type="u32", description="per-stream monotonic sequence"),
        HeaderField(offset=8, name="ack_input_seq", type="u32", description="last applied input seq of this client"),
        HeaderField(offset=12, name="codec", type="u8", description="1 JPEG, 2 PNG, 3 H.264 AU, 4 raw RGBA"),
        HeaderField(offset=13, name="flags", type="u8", description="b0 keyframe, b1 forced, b2 meta, b3 placeholder"),
        HeaderField(offset=14, name="width", type="u16", description="pixels"),
        HeaderField(offset=16, name="height", type="u16", description="pixels"),
        HeaderField(offset=18, name="meta_len", type="u16", description="bytes of UTF-8 JSON meta after the header"),
        HeaderField(offset=20, name="payload_len", type="u32", description="bytes of encoded image after the meta"),
        HeaderField(offset=24, name="server_time_ms", type="f64", description="epoch milliseconds"),
    ]
)


class WsSchema(BaseModel):
    """Pulls every WebSocket model into OpenAPI components (``GET /api/_schema/ws``)."""

    client: ClientMsg
    server: ServerMsg
    frame_header: FrameHeader
    arena_state: ArenaState
    arena_map: ArenaMap
    arena_meta: DetectionMeta
    data_victim_meta: VictimFrameMeta
    vision_meta: VisionFrameMeta
    vision_tabs: TabList
    robot_status: RobotStatus
    robot_frame_meta: RobotFrameMeta
    jobs: JobsTopic
    job_detail: JobDetail
    job_log: JobLog
    metric: MetricEntry
    event: EventPayload


def ws_schema_example() -> WsSchema:
    """One minimal valid instance (the endpoint exists for its schema, the values are placeholders)."""
    return WsSchema(
        client=PingMsg(),
        server=PongMsg(server_time_ms=0.0),
        frame_header=FRAME_HEADER,
        arena_state=ArenaState(
            pose=ArenaPose(x=0, z=0, yaw_deg=0),
            nav=ArenaNav(state="idle", auto=False, returning=False, finished=False),
            tof={},
            coverage=ArenaCoverage(visited=0, total=0, pct=0),
            victims=ArenaVictims(mapped=0, total=0, signaling=False, reported=0),
            fps=0,
        ),
        arena_map=ArenaMap(
            maze_rev=0, cols=0, rows=0, floors=1, tile_size_m=0.3, start=[0, 0, 0], visited=[], walls=[], victims=[]
        ),
        arena_meta=DetectionMeta(cam="left", seq=0),
        data_victim_meta=VictimFrameMeta(
            capture_seq=0, seed=0, w=640, h=480, label="", victim_id="", victim_type="", victim_subtype="",
            mode="maze", category="all", location="",
            pose=VictimPoseMeta(dist_cm=0, height_cm=0, yaw_deg=0),
            lighting=VictimLightingMeta(led=0, exposure=0, kelvin=0, surface_noise=0),
            noise=VictimNoiseMeta(grain=0, jpeg_quality=100, motion_blur_k=0, vignette=0, chromatic_px=0),
            noise_applied=False,
        ),
        vision_meta=VisionFrameMeta(tab="t1", role="out", seq=0, rev=1, source="sim.left", w=640, h=480, src_w=640, src_h=480),
        vision_tabs=TabList(active="t1", tabs=[]),
        robot_status=RobotStatus(),
        robot_frame_meta=RobotFrameMeta(endpoint="vision", captured_ms=0.0),
        jobs=JobsSnapshot(jobs=[]),
        job_detail=JobDetail(),
        job_log=JobLog(id="", lines=[]),
        metric=MetricEntry(t=0.0),
        event=SettingsChanged(paths=[]),
    )
