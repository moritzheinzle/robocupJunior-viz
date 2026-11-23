"""Eval debug data (issue #150): what a finished eval records so any of its camera frames can be re-rendered, and
the headless re-render + graph evaluation.

Recorded per run (``runs/<id>/artifacts/``):

* ``debug/scene.json``: maze document (canonical v1.0), lighting, fisheye lens, eval render size, ``scene_hash``.
* ``combos/<slug>/debug/graph.json``: the vision graph exactly as it ran (after preset overrides).
* ``combos/<slug>/debug/frames.npz``: one row per evaluated camera frame (pose, tile, wall flags, the eval's detection).
* ``combos/<slug>/debug/meta.json``: version, counts, a ``stateful`` flag (graphs with temporal voting cannot be replayed
  frame by frame), and the speed.

No camera image is stored. A frame is re-rendered from its pose with the same ``build_eval_scene`` rig and the stored
lighting/lens, and the stored graph is run on it. GL work (:class:`DebugScene`) is engine-thread only; everything else
(:class:`DebugGeometry`, :class:`GraphRunner`) is plain CPU code.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..render.fisheye_rig import FisheyeParams
from ..render.mesh_builder import build_alu_posts_mesh, build_walls_mesh
from ..render.pbr_renderer import LightingSettings, OverheadLight
from ..render.victim_gt import project_victim_gt_box
from ..vision.graph import VisionGraph
from .maze_evaluator import (
    EVAL_CUBE_SIZE,
    EVAL_OUT_H,
    EVAL_OUT_W,
    DebugFrame,
    _create_eval_robot,
    _render_camera_pair,
    build_eval_scene,
    graph_detection,
    release_eval_scene,
)
from .maze_schema import MazeData, maze_data_to_v1_dict, maze_from_dict

DEBUG_VERSION = 1
SCENE_REL = "debug/scene.json"
GT_MAX_DIST_M = 0.55  # same visibility convention as the live arena's vision events
GT_MIN_PX = 10
MAX_CANDIDATES = 80


class NoDebugData(Exception):
    """The run (or combo) was recorded without debug data, or it cannot be read; ``str(exc)`` says why."""


# -- recording ------------------------------------------------------------------------------------------------


def lighting_to_dict(lighting: LightingSettings) -> dict[str, Any]:
    return dataclasses.asdict(lighting)


def lighting_from_dict(d: dict[str, Any]) -> LightingSettings:
    d = dict(d)
    lights = [OverheadLight(**x) for x in d.pop("overhead_lights", [])]
    out = LightingSettings(**d)
    if lights:
        out.overhead_lights = lights
    return out


def scene_doc(maze: MazeData, lighting: LightingSettings, fisheye: FisheyeParams, cam_hz: float, max_sim_s: float) -> dict[str, Any]:
    body = {
        "maze": maze_data_to_v1_dict(maze),
        "lighting": lighting_to_dict(lighting),
        "fisheye": dataclasses.asdict(fisheye),
        "render": {"cube_size": EVAL_CUBE_SIZE, "width": EVAL_OUT_W, "height": EVAL_OUT_H},
    }
    h = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return {"version": DEBUG_VERSION, "scene_hash": h, "cam_hz": float(cam_hz), "max_sim_s": float(max_sim_s), **body}


def graph_is_stateful(graph_dict: dict[str, Any]) -> bool:
    """True when a node keeps state across frames (temporal voting), so a single re-rendered frame can differ."""
    return any(n.get("op") == "onnx_classifier" and int(n.get("params", {}).get("temporal_votes", 1)) > 1 for n in graph_dict.get("nodes", []))


def write_frames_npz(frames: list[DebugFrame]) -> bytes:
    bio = BytesIO()
    f64 = lambda name: np.array([getattr(f, name) for f in frames], dtype=np.float64)  # noqa: E731
    np.savez_compressed(
        bio,
        sim_time_s=f64("sim_time_s"), x=f64("x"), y=f64("y"), z=f64("z"), yaw_rad=f64("yaw_rad"), pitch_rad=f64("pitch_rad"),
        tile=np.array([f.tile for f in frames], dtype=np.int32).reshape(-1, 3),
        has_left_wall=np.array([f.has_left_wall for f in frames], dtype=bool),
        has_right_wall=np.array([f.has_right_wall for f in frames], dtype=bool),
        det_cam=np.array([f.det_cam for f in frames], dtype="U8"),
        det_label=np.array([f.det_label for f in frames], dtype="U32"),
        det_conf=f64("det_conf"),
    )
    return bio.getvalue()


def read_frames_npz(path: Path) -> list[DebugFrame]:
    with np.load(path, allow_pickle=False) as d:
        return [
            DebugFrame(
                sim_time_s=float(d["sim_time_s"][i]), x=float(d["x"][i]), y=float(d["y"][i]), z=float(d["z"][i]),
                yaw_rad=float(d["yaw_rad"][i]), pitch_rad=float(d["pitch_rad"][i]),
                tile=(int(d["tile"][i][0]), int(d["tile"][i][1]), int(d["tile"][i][2])),
                has_left_wall=bool(d["has_left_wall"][i]), has_right_wall=bool(d["has_right_wall"][i]),
                det_cam=str(d["det_cam"][i]), det_label=str(d["det_label"][i]), det_conf=float(d["det_conf"][i]),
            )
            for i in range(len(d["sim_time_s"]))
        ]


def write_scene(run: Any, doc: dict[str, Any]) -> None:
    run.write_json(SCENE_REL, doc)


def write_combo_debug(run: Any, slug: str, res: Any, scene_hash: str, speed: float) -> None:
    """Store graph, frames and meta of one finished combo (``res`` is an ``EvalResult``)."""
    if run is None or res.graph_dict is None or not res.debug_frames:
        return
    base = f"combos/{slug}/debug"
    run.write_json(f"{base}/graph.json", res.graph_dict)
    run.add_artifact(write_frames_npz(res.debug_frames), f"{base}/frames.npz")
    run.write_json(
        f"{base}/meta.json",
        {
            "version": DEBUG_VERSION, "slug": slug, "combo": res.combo_name, "frames": len(res.debug_frames),
            "scene_hash": scene_hash, "stateful": graph_is_stateful(res.graph_dict), "speed": float(speed),
            "graph_hash": graph_hash_of(res.graph_dict),
        },
    )


def graph_hash_of(graph_dict: dict[str, Any]) -> str:
    canon = {
        "nodes": sorted(([n["id"], n["op"], n["params"], n["bypass"]] for n in graph_dict["nodes"]), key=lambda x: x[0]),
        "links": sorted([lk["src_node"], lk["src_pin"], lk["dst_node"], lk["dst_pin"]] for lk in graph_dict["links"]),
    }
    return hashlib.sha256(json.dumps(canon, sort_keys=True, default=str).encode()).hexdigest()[:16]


# -- loading --------------------------------------------------------------------------------------------------


@dataclass
class DebugBundle:
    """Everything stored for one combo; immutable after load."""

    slug: str
    meta: dict[str, Any]
    scene: dict[str, Any]
    graph: dict[str, Any]
    frames: list[DebugFrame]

    @property
    def scene_hash(self) -> str:
        return str(self.scene["scene_hash"])

    def fisheye(self) -> FisheyeParams:
        return FisheyeParams(**self.scene["fisheye"])

    def lighting(self) -> LightingSettings:
        return lighting_from_dict(self.scene["lighting"])

    def maze(self) -> MazeData:
        return maze_from_dict(self.scene["maze"])


def read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def has_debug(art_dir: Path, slug: str) -> bool:
    return (art_dir / SCENE_REL).is_file() and (art_dir / "combos" / slug / "debug" / "meta.json").is_file()


def load_bundle(art_dir: Path, slug: str) -> DebugBundle:
    """Read a combo's debug data; :class:`NoDebugData` when absent, from an older format or unreadable."""
    if not has_debug(art_dir, slug):
        raise NoDebugData("this run has no debug data, re-run the eval")
    base = art_dir / "combos" / slug / "debug"
    try:
        meta = read_json(base / "meta.json")
        scene = read_json(art_dir / SCENE_REL)
        if int(meta.get("version", 0)) != DEBUG_VERSION or int(scene.get("version", 0)) != DEBUG_VERSION:
            raise NoDebugData("the debug data of this run has an unsupported format version, re-run the eval")
        if meta.get("scene_hash") != scene.get("scene_hash"):
            raise NoDebugData("the debug data of this run is inconsistent, re-run the eval")
        graph = read_json(base / "graph.json")
        frames = read_frames_npz(base / "frames.npz")
        scene_check = scene["maze"], scene["lighting"], scene["fisheye"]  # noqa: F841 (presence)
    except NoDebugData:
        raise
    except Exception as exc:  # noqa: BLE001
        raise NoDebugData(f"the debug data of this run is unreadable ({type(exc).__name__}), re-run the eval") from None
    if not frames:
        raise NoDebugData("this combo recorded no frames")
    return DebugBundle(slug=slug, meta=meta, scene=scene, graph=graph, frames=frames)


# -- geometry (CPU) -------------------------------------------------------------------------------------------


class DebugGeometry:
    """Maze, wall AABBs and a robot to place cameras: no GL. Thread-safe (the robot is posed under a lock)."""

    def __init__(self, scene: dict[str, Any]) -> None:
        self.maze = maze_from_dict(scene["maze"])
        self.fisheye = FisheyeParams(**scene["fisheye"])
        _, aabbs = build_walls_mesh(self.maze)
        _, posts = build_alu_posts_mesh(self.maze)
        self.aabbs = [*aabbs, *posts]
        self._robot = _create_eval_robot(self.maze, self.aabbs, 0.28)
        self._lock = threading.Lock()

    def pose(self, f: DebugFrame) -> Any:
        r = self._robot
        r.x, r.y, r.z, r.yaw_rad, r.pitch_rad, r._sim_time = f.x, f.y, f.z, f.yaw_rad, f.pitch_rad, f.sim_time_s
        return r

    def gt_boxes(self, f: DebugFrame) -> dict[str, list[tuple[int, int, int, int] | None]]:
        """Raw-frame GT box per victim (``maze.victims`` order) for each camera, None when not visible."""
        with self._lock:
            l_pos, l_rot, r_pos, r_rot, _, _ = self.pose(f).side_cameras_and_leds()
        out: dict[str, list[tuple[int, int, int, int] | None]] = {}
        for cam, pos, rot in (("left", l_pos, l_rot), ("right", r_pos, r_rot)):
            out[cam] = [
                project_victim_gt_box(
                    self.maze, v, pos, rot, self.fisheye, EVAL_OUT_W, EVAL_OUT_H,
                    wall_aabbs=self.aabbs, max_dist_m=GT_MAX_DIST_M, min_px=GT_MIN_PX,
                )
                for v in self.maze.victims
            ]
        return out


# -- GL re-render (engine thread only) ------------------------------------------------------------------------


class DebugScene:
    """A private eval rig (renderer + fisheye rig) for one stored scene. Engine thread only."""

    def __init__(self, app_ctx: Any, bundle: DebugBundle) -> None:
        from .maze_evaluator import drain_gl_errors

        self.ctx = app_ctx
        self.key = bundle.scene_hash
        self.maze = bundle.maze()
        self.lighting = bundle.lighting()
        self.fisheye = bundle.fisheye()
        drain_gl_errors()
        self.renderer, self.rig, self.aabbs = build_eval_scene(app_ctx, self.maze)
        self._robot = _create_eval_robot(self.maze, self.aabbs, 0.28)
        self.last_used = 0.0

    def render_pair(self, f: DebugFrame) -> tuple[np.ndarray, np.ndarray]:
        r = self._robot
        r.x, r.y, r.z, r.yaw_rad, r.pitch_rad, r._sim_time = f.x, f.y, f.z, f.yaw_rad, f.pitch_rad, f.sim_time_s
        return _render_camera_pair(r, self.renderer, self.rig, self.lighting, self.fisheye)

    def release(self) -> None:
        release_eval_scene(self.ctx, self.renderer, self.rig)


# -- graph evaluation (CPU) -----------------------------------------------------------------------------------


@dataclass
class NodeInfo:
    id: int
    op: str
    title: str
    info: str
    ms: float
    bypass: bool
    has_preview: bool


@dataclass
class Roi:
    index: int
    bbox: tuple[int, int, int, int]
    src_bbox: tuple[int, int, int, int]
    area: float
    circ: float
    aspect: float
    sol: float


@dataclass
class Candidate:
    src_bbox: tuple[int, int, int, int]
    area: float
    reason: str | None  # ellipse_filter rejection reason, None when the filter keeps it (or there is no filter)
    contour: Any = field(default=None, repr=False)


@dataclass
class GraphCaps:
    """Which diagnosable stages a graph has; a missing stage is reported as n/a, never guessed."""

    contours: bool
    shape: bool
    classifier: bool
    rings: bool
    crop_index: int | None  # ROI the classifier looks at
    ring_index: int | None  # ROI the cognitive ring sampler looks at


def graph_caps(graph: VisionGraph) -> GraphCaps:
    ops: dict[str, list[Any]] = {}
    for n in graph.nodes.values():
        if not n.bypass:
            ops.setdefault(n.op, []).append(n)

    def idx(op: str) -> int | None:
        return int(ops[op][0].params.get("index", 0)) if op in ops else None

    return GraphCaps(
        contours="find_contours" in ops, shape="ellipse_filter" in ops, classifier="onnx_classifier" in ops,
        rings="cognitive_rings" in ops, crop_index=idx("roi_crop"), ring_index=idx("cognitive_rings"),
    )


@dataclass
class FrameEval:
    nodes: list[NodeInfo]
    rois: list[Roi]
    candidates: list[Candidate]
    detection: tuple[str, float] | None
    sub: str
    ring_info: str
    previews: dict[int, np.ndarray]
    output: np.ndarray


class GraphRunner:
    """One private copy of a stored graph. ``run`` is serialised; the graph never touches GL or the live Vision tabs."""

    def __init__(self, graph_dict: dict[str, Any], fisheye: FisheyeParams) -> None:
        self.graph = VisionGraph.from_dict(json.loads(json.dumps(graph_dict)))
        self.graph.active_calib = fisheye
        self.graph.keep_pin_values = True
        self.caps = graph_caps(self.graph)
        self._lock = threading.Lock()

    def run(self, bgr: np.ndarray, with_candidates: bool = True) -> FrameEval:
        from ..vision.nodes.contours import ellipse_gate_reason

        g = self.graph
        with self._lock:
            out = g.evaluate(bgr)
            det, sub = graph_detection(g)
            h, w = bgr.shape[:2]
            nodes = [
                NodeInfo(
                    id=n.id, op=n.op, title=n.title, info=n.last_info, ms=float(n.last_ms), bypass=n.bypass,
                    has_preview=n.id in g.node_previews,
                )
                for n in g.nodes.values()
            ]
            order = {nid: i for i, nid in enumerate(g._topo_order())}
            nodes.sort(key=lambda n: order.get(n.id, 1_000_000))
            rois = [
                Roi(
                    index=i, bbox=tuple(int(v) for v in r["bbox"]), src_bbox=tuple(int(v) for v in r.get("src_bbox", r["bbox"])),
                    area=float(r.get("area", 0.0)), circ=float(r.get("circ", 0.0)), aspect=float(r.get("aspect", 0.0)),
                    sol=float(r.get("sol", 0.0)),
                )
                for i, r in enumerate(g.last_rois) if r.get("bbox") is not None
            ]
            cands: list[Candidate] = []
            if with_candidates and g.last_pin_values is not None:
                ell = next((n for n in g.nodes.values() if n.op == "ellipse_filter" and not n.bypass), None)
                conts: list[Any] = []
                for n in g.nodes.values():
                    if n.op == "find_contours" and not n.bypass and n.outputs:
                        conts += list(g.last_pin_values.get(n.outputs[0].id) or [])
                conts.sort(key=cv2.contourArea, reverse=True)
                for c in conts[:MAX_CANDIDATES]:
                    x, y, bw, bh = cv2.boundingRect(c)
                    cands.append(Candidate(
                        src_bbox=g.source_box((x, y, x + bw, y + bh), w, h), area=float(cv2.contourArea(c)),
                        reason=ellipse_gate_reason(c, ell.params) if ell is not None else None, contour=c,
                    ))
            ring = next((n.last_info for n in g.nodes.values() if n.op == "cognitive_rings" and not n.bypass), "")
            return FrameEval(
                nodes=nodes, rois=rois, candidates=cands, detection=det, sub=sub, ring_info=ring,
                previews={k: v.copy() for k, v in g.node_previews.items()}, output=out.copy(),
            )
