"""Event-driven + ring-buffer vision event capture and hard-example dataset exporter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Literal

import cv2
import numpy as np

from .schemas.vision_events import (
    MissReason,
    VisionBoxDto,
    VisionEventInfo,
    VisionEventKind,
    VisionExportItem,
    VisionExportResult,
    VisionPoseDto,
)

_WALL_INWARD_NORMAL: dict[str, tuple[float, float]] = {
    "north": (0.0, 1.0),
    "south": (0.0, -1.0),
    "east": (-1.0, 0.0),
    "west": (1.0, 0.0),
}

_WALL_OFFSET: dict[str, tuple[float, float]] = {
    "north": (0.0, -1.0),
    "south": (0.0, 1.0),
    "east": (1.0, 0.0),
    "west": (-1.0, 0.0),
}


def _victim_label(v: Any) -> str:
    if getattr(v, "type", "") == "smiley":
        return str(getattr(v, "subtype", "happy") or "happy")
    return str(getattr(v, "subtype", "cognitive") or "cognitive")


def _victim_world_pos(v: Any, maze: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return (center_world_xyz, inward_wall_normal_xyz) for a VictimSpec."""
    s = float(maze.settings.tile_size_m)
    wh = float(maze.settings.wall_height_m)
    half_wall = float(getattr(maze.settings, "wall_thickness_m", 0.012)) * 0.5
    tile = maze.tiles.get((int(v.col), int(v.row), int(getattr(v, "elevation_level", 0))))
    base_y = float(tile.elevation_m) if tile is not None else float(getattr(v, "elevation_level", 0)) * wh
    mount_y = float(v.mount_y_m) if getattr(v, "mount_y_m", None) is not None else wh * 0.5
    ox, oy = getattr(v, "offset_xy", (0.0, 0.0))
    dx, dz = _WALL_OFFSET.get(str(v.wall_side), (0.0, -1.0))
    nx, nz = _WALL_INWARD_NORMAL.get(str(v.wall_side), (0.0, 1.0))
    # Tangent along wall
    tx, tz = -nz, nx
    dist_from_center = s * 0.5 - half_wall - float(getattr(v, "protrusion_m", 0.0012))
    cx = (int(v.col) + 0.5) * s + dx * dist_from_center + tx * float(ox)
    cz = (int(v.row) + 0.5) * s + dz * dist_from_center + tz * float(ox)
    cy = base_y + mount_y + float(oy)
    return np.array([cx, cy, cz], dtype=np.float32), np.array([nx, 0.0, nz], dtype=np.float32)


def _project_point_fisheye(
    pt_world: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    calib: Any,
    width: int = 640,
    height: int = 480,
) -> tuple[float, float] | None:
    """Project a 3D world point through the Kannala-Brandt fisheye model to pixel (u, v)."""
    local = cam_rot.T @ (pt_world - cam_pos)
    lx, ly, lz = float(local[0]), float(local[1]), float(local[2])
    r_xy = math.hypot(lx, ly)
    theta = math.atan2(r_xy, lz)
    theta_max = math.radians(max(60.0, min(200.0, float(calib.fov_deg))) * 0.5)
    if lz <= 0.0 or theta > theta_max:
        return None
    t2 = theta * theta
    k1, k2, k3, k4 = float(calib.k1), float(calib.k2), float(calib.k3), float(calib.k4)
    theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    t2_max = theta_max * theta_max
    theta_d_max = max(theta_max * (1.0 + t2_max * (k1 + t2_max * (k2 + t2_max * (k3 + t2_max * k4)))), 1e-4)
    r_norm = theta_d / theta_d_max
    inv_xy = (r_norm / r_xy) if r_xy > 1e-6 else 0.0
    px = lx * inv_xy
    py = ly * inv_xy
    sensor_aspect = float(width) / max(float(height), 1.0)
    u = float(calib.cx_norm) + px / (2.0 * sensor_aspect * float(calib.aspect_ratio))
    v = float(calib.cy_norm) - py / 2.0  # image y is top-down
    return u * width, v * height


def project_victim_to_fisheye(
    victim: Any,
    maze: Any,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    calib: Any,
    width: int = 640,
    height: int = 480,
    max_dist_m: float = 0.55,
) -> VisionBoxDto | None:
    """Return the projected 2D fisheye bounding box of a ground-truth victim, or None if not clearly in view."""
    v_pos, v_norm = _victim_world_pos(victim, maze)
    to_cam = cam_pos - v_pos
    dist = float(np.linalg.norm(to_cam))
    if dist < 0.04 or dist > max_dist_m:
        return None
    if float(np.dot(v_norm, to_cam / dist)) < 0.25:
        return None
    cam_fwd = cam_rot[:, 2]
    if float(np.dot(cam_fwd, -to_cam / dist)) < 0.30:
        return None

    half = 0.5 * float(getattr(victim, "diameter_m", 0.055)) * float(getattr(victim, "scale", 1.0))
    tang = np.array([-v_norm[2], 0.0, v_norm[0]], dtype=np.float32)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    pts = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            corner = v_pos + tang * (sx * half) + up * (sy * half)
            uv = _project_point_fisheye(corner, cam_pos, cam_rot, calib, width, height)
            if uv is not None:
                pts.append(uv)
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0.0, min(xs) - 4.0)
    y0 = max(0.0, min(ys) - 4.0)
    x1 = min(float(width), max(xs) + 4.0)
    y1 = min(float(height), max(ys) + 4.0)
    if (x1 - x0) < 10.0 or (y1 - y0) < 10.0:
        return None
    return VisionBoxDto(x0=round(x0, 1), y0=round(y0, 1), x1=round(x1, 1), y1=round(y1, 1), label=_victim_label(victim), conf=1.0)


def _iou(a: VisionBoxDto, b: VisionBoxDto) -> float:
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a.x1 - a.x0) * (a.y1 - a.y0))
    area_b = max(1.0, (b.x1 - b.x0) * (b.y1 - b.y0))
    return inter / (area_a + area_b - inter)


@dataclass
class _StoredEvent:
    info: VisionEventInfo
    jpeg: bytes


@dataclass
class VisionEventRecorder:
    """Thread-safe ring-buffer + optional disk recorder for Arena/Eval vision events."""

    maxlen: int = 60
    cooldown_s: float = 2.5
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _ring: deque[_StoredEvent] = field(init=False, repr=False)
    _by_id: dict[str, _StoredEvent] = field(default_factory=dict, init=False, repr=False)
    _seq: int = 0
    _last_emit: dict[tuple[Any, ...], float] = field(default_factory=dict, init=False, repr=False)
    _miss_streak: dict[tuple[str, str], int] = field(default_factory=dict, init=False, repr=False)
    _last_keyframe_t: float = 0.0
    _run_id: str | None = None
    _events_dir: Path | None = None

    def __post_init__(self) -> None:
        self._ring = deque(maxlen=self.maxlen)

    def start_recording(self, run_id: str, run_dir: Path) -> None:
        ev_dir = run_dir / "vision_events"
        ev_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._run_id = run_id
            self._events_dir = ev_dir

    def stop_recording(self) -> str | None:
        with self._lock:
            rid = self._run_id
            self._run_id = None
            self._events_dir = None
            return rid

    def status(self) -> tuple[bool, str | None]:
        with self._lock:
            return (self._events_dir is not None), self._run_id

    def list_events(self) -> list[VisionEventInfo]:
        with self._lock:
            return [e.info for e in reversed(self._ring)]

    def get_image(self, event_id: str) -> bytes | None:
        with self._lock:
            st = self._by_id.get(event_id)
            return st.jpeg if st is not None else None

    def record_tick(
        self,
        *,
        maze: Any,
        robot: Any,
        calib: Any,
        l_bgr: np.ndarray,
        r_bgr: np.ndarray,
        result: Any,
        l_pos: np.ndarray,
        l_rot: np.ndarray,
        r_pos: np.ndarray,
        r_rot: np.ndarray,
    ) -> None:
        now = time.monotonic()
        sim_t = float(getattr(robot, "sim_time_s", 0.0))
        pose = VisionPoseDto(
            x=round(float(robot.x), 3),
            z=round(float(robot.z), 3),
            yaw_deg=round(math.degrees(float(robot.yaw_rad)), 1),
            floor=int(getattr(robot, "current_floor", 0)),
        )
        victims = list(getattr(maze, "victims", ()))
        cams = (
            ("left", l_bgr, result.left, l_pos, l_rot),
            ("right", r_bgr, result.right, r_pos, r_rot),
        )
        for cam_name, bgr, det, c_pos, c_rot in cams:
            h, w = bgr.shape[:2]
            boxes = [VisionBoxDto(**b) for b in (getattr(det, "src_boxes", None) or getattr(det, "boxes", ()))]  # raw-frame space, like the GT
            # Find any ground-truth victim clearly visible in this camera
            visible_gt: list[tuple[Any, VisionBoxDto]] = []
            for v in victims:
                gbox = project_victim_to_fisheye(v, maze, c_pos, c_rot, calib, w, h)
                if gbox is not None:
                    visible_gt.append((v, gbox))

            kind: VisionEventKind | None = None
            gt_label: str | None = None
            gt_box: VisionBoxDto | None = None
            miss_reason: MissReason | None = None
            dedup_key: tuple[Any, ...] | None = None

            if det.detected:
                if visible_gt:
                    kind = "tp"
                    v_match, gt_box = visible_gt[0]
                    gt_label = _victim_label(v_match)
                    dedup_key = (cam_name, "tp", str(getattr(v_match, "id", "")))
                else:
                    kind = "fp"
                    dedup_key = (cam_name, "fp", round(pose.x, 1), round(pose.z, 1))
                for v, _ in visible_gt:
                    self._miss_streak.pop((cam_name, str(getattr(v, "id", ""))), None)
            elif boxes and 0.25 <= float(det.conf) < 0.65:
                kind = "low_conf"
                dedup_key = (cam_name, "low_conf", round(pose.x, 1), round(pose.z, 1))
            elif visible_gt:
                v_miss, gt_box = visible_gt[0]
                vid = str(getattr(v_miss, "id", ""))
                streak = self._miss_streak.get((cam_name, vid), 0) + 1
                self._miss_streak[(cam_name, vid)] = streak
                if streak >= 3:
                    kind = "miss"
                    gt_label = _victim_label(v_miss)
                    miss_reason = "cnn_reject" if any(_iou(b, gt_box) > 0.15 for b in boxes) else "roi_miss"
                    dedup_key = (cam_name, "miss", vid)
            elif self._events_dir is not None and (now - self._last_keyframe_t) >= 1.0 and cam_name == "left":
                kind = "keyframe"
                self._last_keyframe_t = now
                dedup_key = ("keyframe", int(now))

            if kind is None or dedup_key is None:
                continue
            if (now - self._last_emit.get(dedup_key, 0.0)) < self.cooldown_s:
                continue
            self._last_emit[dedup_key] = now

            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok:
                continue
            jpeg_bytes = buf.tobytes()

            suggested = "negative" if kind == "fp" else (gt_label or str(det.label or "happy"))
            with self._lock:
                self._seq += 1
                ev_id = f"ev_{self._seq:05d}_{cam_name}"
                info = VisionEventInfo(
                    id=ev_id,
                    seq=self._seq,
                    t_s=round(time.time(), 3),
                    sim_time_s=round(sim_t, 2),
                    cam=cam_name,  # type: ignore[arg-type]
                    kind=kind,
                    label=str(det.label or ""),
                    conf=round(float(det.conf), 3),
                    gt_label=gt_label,
                    miss_reason=miss_reason,
                    boxes=boxes,
                    gt_box=gt_box,
                    pose=pose,
                    suggested_label=suggested,
                    image_url=f"/api/arena/vision-events/{ev_id}/image",
                )
                stored = _StoredEvent(info=info, jpeg=jpeg_bytes)
                if len(self._ring) == self._ring.maxlen:
                    evicted = self._ring.popleft()
                    self._by_id.pop(evicted.info.id, None)
                self._ring.append(stored)
                self._by_id[ev_id] = stored

                ev_dir = self._events_dir
                run_id = self._run_id
                if ev_dir is not None and run_id is not None:
                    (ev_dir / f"{ev_id}.jpg").write_bytes(jpeg_bytes)
                    disk_info = info.model_copy(
                        update={"image_url": f"/api/runs/{run_id}/vision-events/{ev_id}/image"}
                    )
                    with (ev_dir / "events.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(disk_info.model_dump_json() + "\n")


def load_run_vision_events(run_dir: Path) -> list[VisionEventInfo]:
    """Read persisted vision events from ``runs/<id>/vision_events/events.jsonl``."""
    jsonl = run_dir / "vision_events" / "events.jsonl"
    if not jsonl.exists():
        return []
    out: list[VisionEventInfo] = []
    for ln in jsonl.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        out.append(VisionEventInfo.model_validate_json(ln))
    return out


def export_events_to_dataset(
    *,
    datasets_root: Path,
    dataset_name: str,
    items: list[VisionExportItem],
    recorder: VisionEventRecorder,
    run_dir_resolver: Any,
    target_size: int = 32,
) -> VisionExportResult:
    """Crop selected vision events into ``datasets/<dataset_name>/`` (append or new) for ``cnn_trainer``."""
    safe_name = "".join(c for c in dataset_name.strip() if c.isalnum() or c in ("-", "_"))
    if not safe_name:
        raise ValueError("Invalid dataset_name")
    ds_dir = datasets_root / safe_name
    img_dir = ds_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ds_dir / "metadata.jsonl"

    run_events_cache: dict[str, dict[str, VisionEventInfo]] = {}
    exported = 0
    classes: set[str] = set()
    lines: list[str] = []

    if meta_path.exists():
        for ln in meta_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    classes.add(str(json.loads(ln).get("label", "")))
                except Exception:
                    pass

    for item in items:
        jpeg_bytes: bytes | None = None
        ev_info: VisionEventInfo | None = None
        if item.run_id:
            rdir = run_dir_resolver(item.run_id)
            if item.run_id not in run_events_cache:
                run_events_cache[item.run_id] = {e.id: e for e in load_run_vision_events(rdir)}
            ev_info = run_events_cache[item.run_id].get(item.id)
            img_path = rdir / "vision_events" / f"{item.id}.jpg"
            if img_path.exists():
                jpeg_bytes = img_path.read_bytes()
        else:
            jpeg_bytes = recorder.get_image(item.id)
            for e in recorder.list_events():
                if e.id == item.id:
                    ev_info = e
                    break

        if jpeg_bytes is None or ev_info is None:
            continue
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        box = ev_info.gt_box or (ev_info.boxes[0] if ev_info.boxes else None)
        if box is not None:
            pad_x = max(4.0, (box.x1 - box.x0) * 0.12)
            pad_y = max(4.0, (box.y1 - box.y0) * 0.12)
            x0 = max(0, int(box.x0 - pad_x))
            y0 = max(0, int(box.y0 - pad_y))
            x1 = min(w, int(box.x1 + pad_x))
            y1 = min(h, int(box.y1 + pad_y))
            crop = bgr[y0:y1, x0:x1] if (x1 > x0 + 4 and y1 > y0 + 4) else bgr
        else:
            crop = bgr

        resized = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
        fname = f"images/{ev_info.id}_{exported:04d}.png"
        cv2.imwrite(str(ds_dir / fname), resized)
        lbl = item.label.strip() or ev_info.suggested_label or "negative"
        classes.add(lbl)
        lines.append(
            json.dumps(
                {
                    "file": fname,
                    "label": lbl,
                    "source": "hard_example",
                    "kind": ev_info.kind,
                    "cam": ev_info.cam,
                }
            )
        )
        exported += 1

    if lines:
        with meta_path.open("a", encoding="utf-8") as fh:
            for ln in lines:
                fh.write(ln + "\n")

    return VisionExportResult(
        dataset_dir=str(ds_dir),
        exported=exported,
        classes=sorted(c for c in classes if c),
    )
