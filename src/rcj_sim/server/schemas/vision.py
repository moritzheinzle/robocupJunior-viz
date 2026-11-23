"""Vision section DTOs (chunk E1): node catalog with param specs, tabs, sources, presets and the stream meta."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .arena import DetectionBox


class PinInfo(BaseModel):
    name: str
    pin_type: str


class ParamOption(BaseModel):
    value: Any
    label: str


class ParamSpecDto(BaseModel):
    """One entry of a node's ``params_spec`` (see ``vision/registry.py``)."""

    type: Literal["int", "float", "bool", "str", "enum"]
    min: float | None = None
    max: float | None = None
    step: float | None = None
    odd: bool = False
    label: str | None = None
    options: list[ParamOption] = Field(default_factory=list)
    visible_if: dict[str, Any] | None = None


class NodeInfo(BaseModel):
    op: str
    category: str
    label: str
    inputs: list[PinInfo]
    outputs: list[PinInfo]
    default_params: dict[str, Any]
    params_spec: dict[str, ParamSpecDto]


class NodeCatalog(BaseModel):
    nodes: list[NodeInfo]


class TabSource(BaseModel):
    """Where a tab's frames come from; ``kind`` is a key of ``GET /api/vision/sources``."""

    kind: str = "sim.left"
    dataset: str | None = None  # kind "dataset"
    sample: int = 0


class SourceInfo(BaseModel):
    key: str
    label: str
    available: bool  # delivering a fresh frame right now (state "live")
    state: Literal["live", "stale", "unavailable"] = "live"  # stale: the newest frame is older than 3 s
    reason: str = ""  # why it is not live
    next_step: str = ""  # what the user can do about it
    age_s: float | None = None  # age of the newest frame of a live/stale source


class SourceList(BaseModel):
    sources: list[SourceInfo]


class TabSummary(BaseModel):
    id: str
    name: str
    rev: int
    source: TabSource
    inspect_node: int | None = None
    nodes: int
    links: int


class TabList(BaseModel):
    """REST response and ``vision.tabs`` topic payload."""

    active: str
    tabs: list[TabSummary]


class TabDetail(TabSummary):
    graph: dict[str, Any]  # VisionGraph.to_dict(): integer ids and pins, exactly what the legacy desktop UI editor saves
    # Displayed value of params that a legacy key overrides (``ellipse_filter.min_circularity`` while ``min_circ`` is
    # set): node id -> {param: value in force}. Empty for graphs without such keys.
    effective_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stream_src: str
    stream_out: str
    source_status: str = ""  # why the tab's source delivers nothing (e.g. "needs the robot connection"); "" = fine


class TabCreate(BaseModel):
    name: str | None = None
    clone_from: str | None = None
    graph: dict[str, Any] | None = None
    builtin_preset: int | None = Field(None, ge=0)


class TabUpdate(BaseModel):
    """PATCH body: only the given fields change."""

    name: str | None = Field(None, min_length=1, max_length=60)
    source: TabSource | None = None
    inspect_node: int | None = None
    clear_inspect: bool = False
    active: bool | None = None


class GraphPut(BaseModel):
    graph: dict[str, Any]
    base_rev: int | None = None  # 409 when the tab changed since this revision


class ParamPatch(BaseModel):
    key: str
    value: Any = None


class ParamPatchResult(BaseModel):
    rev: int
    node: int
    key: str
    value: Any
    dropped: list[str] = Field(default_factory=list)  # legacy keys removed because they overrode ``key``
    effective_params: dict[str, Any] = Field(default_factory=dict)


class PresetEntry(BaseModel):
    kind: Literal["builtin", "file"]
    name: str
    index: int | None = None  # builtin preset index


class PresetList(BaseModel):
    presets: list[PresetEntry]


class PresetLoad(BaseModel):
    builtin: int | None = Field(None, ge=0)
    file: str | None = None


class PresetSave(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class PresetSaved(BaseModel):
    name: str
    path: str


class NodeTimingMeta(BaseModel):
    id: int
    ms: float
    info: str = ""


class VisionDetectionMeta(BaseModel):
    label: str
    conf: float


class VisionFrameMeta(BaseModel):
    """Frame meta of ``vision.src:<tab>`` / ``vision.out:<tab>`` (header flag b2).

    ``boxes`` are the ROIs the graph found, in pixels of the *source* frame (``src_w`` x ``src_h``); on the ``out``
    stream the picture may be the inspected node or a scaled-up tiny output, so scale boxes by the source size.
    """

    kind: Literal["vision"] = "vision"
    tab: str
    role: Literal["src", "out"]
    seq: int  # evaluation counter of the tab
    rev: int
    source: str
    source_label: str = ""
    w: int
    h: int
    src_w: int
    src_h: int
    inspect_node: int | None = None
    inspected: bool = False
    boxes: list[DetectionBox] = Field(default_factory=list)
    detection: VisionDetectionMeta | None = None
    total_ms: float = 0.0
    nodes: list[NodeTimingMeta] = Field(default_factory=list)
