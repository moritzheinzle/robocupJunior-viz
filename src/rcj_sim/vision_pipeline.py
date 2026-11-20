"""Node-based OpenCV Vision Pipeline engine for RCJ Rescue Maze smiley ROI detection."""

from __future__ import annotations
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import moderngl
import numpy as np


@dataclass
class PinDef:
    id: int
    name: str
    kind: str  # "in" | "out"
    pin_type: str  # "image" | "mask" | "contours"


@dataclass
class VisionNode:
    id: int
    op: str
    title: str
    pos: list[float]  # [x, y]
    params: dict[str, Any] = field(default_factory=dict)
    inputs: list[PinDef] = field(default_factory=list)
    outputs: list[PinDef] = field(default_factory=list)
    bypass: bool = False
    last_ms: float = 0.0
    last_info: str = ""


@dataclass
class VisionLink:
    id: int
    src_node: int
    src_pin: int
    dst_node: int
    dst_pin: int


# (category, op, title, [(in_name, in_type)], [(out_name, out_type)], default_params)
NODE_CATALOG: list[tuple[str, str, str, list[tuple[str, str]], list[tuple[str, str]], dict[str, Any]]] = [
    ("I/O", "source", "Source", [], [("Image", "image")], {"source_mode": 0}),
    ("I/O", "output", "Output", [("Image", "image")], [], {}),
    (
        "Color",
        "grayscale",
        "Grayscale",
        [("In", "image")],
        [("Gray", "image")],
        {"mode": 0},  # 0=BGR->Gray, 1=LAB L, 2=HSV V, 3=Sat, 4=Max-Min
    ),
    (
        "Color",
        "color_convert",
        "Color Convert",
        [("In", "image")],
        [("Out", "image")],
        {"space": 0},  # 0=HSV, 1=LAB, 2=YCrCb
    ),
    (
        "Color",
        "channel_split",
        "Channel Split",
        [("In", "image")],
        [("Ch", "image")],
        {"channel": 0},
    ),
    (
        "Preprocess",
        "clahe",
        "CLAHE",
        [("In", "image")],
        [("Out", "image")],
        {"clip_limit": 2.5, "tile_grid": 8},
    ),
    (
        "Preprocess",
        "blur",
        "Blur",
        [("In", "image")],
        [("Out", "image")],
        {"method": 0, "ksize": 5, "sigma": 1.2},  # 0=Gaussian, 1=Median, 2=Bilateral
    ),
    (
        "Preprocess",
        "sharpen",
        "Sharpen",
        [("In", "image")],
        [("Out", "image")],
        {"amount": 1.2, "radius": 3},
    ),
    (
        "Preprocess",
        "normalize",
        "Contrast Stretch",
        [("In", "image")],
        [("Out", "image")],
        {"alpha": 1.2, "beta": 0.0, "minmax": True},
    ),
    (
        "Threshold",
        "threshold",
        "Threshold / Otsu",
        [("In", "image")],
        [("Mask", "mask")],
        {"mode": 3, "thresh": 120},  # 0=Bin, 1=BinInv, 2=Otsu, 3=OtsuInv, 4=Triangle, 5=TriangleInv
    ),
    (
        "Threshold",
        "adaptive_thresh",
        "Adaptive Thresh",
        [("In", "image")],
        [("Mask", "mask")],
        {"method": 1, "block_size": 21, "c_val": 6, "invert": True},
    ),
    (
        "Threshold",
        "hsv_range",
        "HSV Range",
        [("In", "image")],
        [("Mask", "mask")],
        {"h_min": 0, "h_max": 179, "s_min": 0, "s_max": 255, "v_min": 0, "v_max": 255, "invert": False},
    ),
    (
        "Morphology",
        "morphology",
        "Morphology",
        [("Mask", "mask")],
        [("Mask", "mask")],
        {"op": 1, "shape": 1, "ksize": 3, "iterations": 1},  # 0=Open,1=Close,2=Erode,3=Dilate,4=Grad,5=TopHat,6=BlackHat
    ),
    (
        "Edges",
        "canny",
        "Canny Edges",
        [("In", "image")],
        [("Edges", "mask")],
        {"t1": 50, "t2": 150, "aperture": 3},
    ),
    (
        "Edges",
        "sobel_laplacian",
        "Sobel / Laplacian",
        [("In", "image")],
        [("Out", "image")],
        {"method": 0, "ksize": 3},  # 0=Sobel Mag, 1=Laplacian
    ),
    (
        "Combine",
        "bitwise",
        "Bitwise / Mask",
        [("A", "image"), ("B", "mask")],
        [("Out", "image")],
        {"op": 0},  # 0=Mask Image, 1=AND, 2=OR, 3=XOR, 4=Subtract
    ),
    (
        "Combine",
        "overlay",
        "Overlay Mask",
        [("Base", "image"), ("Mask", "mask")],
        [("Out", "image")],
        {"alpha": 0.45, "color_idx": 0},  # 0=Green, 1=Cyan, 2=Yellow, 3=Red
    ),
    (
        "Logic",
        "and_gate",
        "AND Gate",
        [("A", "mask"), ("B", "mask")],
        [("Out", "mask")],
        {},
    ),
    (
        "Logic",
        "or_gate",
        "OR Gate",
        [("A", "mask"), ("B", "mask")],
        [("Out", "mask")],
        {},
    ),
    (
        "Logic",
        "not_gate",
        "NOT Gate",
        [("In", "mask")],
        [("Out", "mask")],
        {},
    ),
    (
        "ROI / Smiley",
        "find_contours",
        "Find Contours",
        [("Mask", "mask")],
        [("Contours", "contours")],
        {"mode": 0, "min_area": 120, "max_area": 80000},  # 0=External, 1=Tree, 2=List
    ),
    (
        "ROI / Smiley",
        "ellipse_filter",
        "Ellipse Filter",
        [("Contours", "contours"), ("Base", "image")],
        [("Overlay", "image"), ("Contours", "contours"), ("Mask", "mask")],
        {
            "min_area": 180,
            "max_area": 45000,
            "min_aspect": 0.55,
            "max_aspect": 1.80,
            "min_circularity": 0.45,
            "min_solidity": 0.65,
            "draw_ellipse": True,
            "draw_bbox": True,
            "draw_center": True,
        },
    ),
    (
        "ROI / Smiley",
        "hough_circles",
        "Hough Circles",
        [("In", "image")],
        [("Overlay", "image")],
        {"dp": 1.2, "min_dist": 28, "param1": 100, "param2": 32, "min_radius": 8, "max_radius": 110},
    ),
    (
        "Preprocess",
        "gamma",
        "Gamma / Exposure",
        [("In", "image")],
        [("Out", "image")],
        {"gamma": 1.0, "gain": 1.0},
    ),
    (
        "Preprocess",
        "hist_eq",
        "Hist Equalize",
        [("In", "image")],
        [("Out", "image")],
        {"mode": 0},  # 0=LAB L, 1=Gray
    ),
    (
        "Preprocess",
        "invert",
        "Invert",
        [("In", "image")],
        [("Out", "image")],
        {},
    ),
    (
        "Threshold",
        "lab_range",
        "LAB Color Range",
        [("In", "image")],
        [("Mask", "mask")],
        {"l_min": 0, "l_max": 255, "a_min": 0, "a_max": 255, "b_min": 0, "b_max": 255, "invert": False},
    ),
    (
        "Morphology",
        "fill_holes",
        "Fill Holes",
        [("Mask", "mask")],
        [("Mask", "mask")],
        {},
    ),
    (
        "Morphology",
        "blob_filter",
        "Blob Size Filter",
        [("Mask", "mask")],
        [("Mask", "mask")],
        {"min_area": 80, "max_area": 60000},
    ),
    (
        "ROI / Smiley",
        "convex_hull",
        "Convex Hull",
        [("Contours", "contours")],
        [("Contours", "contours"), ("Mask", "mask")],
        {},
    ),
    (
        "Edges",
        "distance_transform",
        "Distance Transform",
        [("Mask", "mask")],
        [("Out", "image")],
        {"metric": 0},  # 0=L2, 1=L1
    ),
    (
        "ROI / Smiley",
        "symmetry_score",
        "Smiley Ring / Symmetry",
        [("Contours", "contours"), ("Base", "image")],
        [("Overlay", "image"), ("Contours", "contours")],
        {"min_area": 180, "max_area": 45000, "min_aspect": 0.55, "min_inner_contrast": 14.0, "min_circ": 0.45},
    ),
    (
        "ROI / Smiley",
        "roi_crop",
        "ROI Crop",
        [("Contours", "contours"), ("Base", "image")],
        [("Crop", "image")],
        {"index": 0, "pad": 0, "square_pad": False, "fit_view": False},
    ),
    (
        "ROI / Smiley",
        "pad_square",
        "Pad to Square",
        [("In", "image")],
        [("Out", "image")],
        {"color": 0},  # 0=White (255), 1=Black (0), 2=Gray (128)
    ),
    (
        "ROI / Smiley",
        "resize",
        "Resize / Scale",
        [("In", "image")],
        [("Out", "image")],
        {"preset": 1, "width": 64, "height": 64, "interp": 0},  # preset: 0=32x32,1=64x64,2=128x128,3=Custom
    ),
    (
        "ROI / Smiley",
        "smiley_32x32",
        "Smiley ROI 32/64",
        [("Contours", "contours"), ("Img/Mask", "image")],
        [("ROI", "image")],
        {"mode": 2, "size": 0, "index": 0, "pad": 4, "square_pad": True, "invert": False},  # size: 0=32,1=64,2=128
    ),
    (
        "ROI / Smiley",
        "smiley_algo",
        "Smiley Algo Classifier",
        [("32x32", "image")],
        [("Annotated", "image")],
        {"curve_thresh": 1.4, "invert": True},
    ),
    (
        "ROI / Smiley",
        "cognitive_rings",
        "Cognitive Ray-Sampler",
        [("Img", "image"), ("Contours", "contours"), ("CNN", "text")],
        [("Annotated", "image"), ("Result", "text")],
        {"num_rays": 16, "sat_thresh": 55, "val_black": 65, "index": 0, "only_when_cognitive": True},
    ),
    (
        "ROI / Smiley",
        "onnx_classifier",
        "ONNX Classifier",
        [("ROI", "image"), ("Contours", "contours")],
        [("Annotated", "image"), ("Label", "text")],
        {"onnx_path": "models/smiley_32x32.onnx", "conf_thresh": 0.55, "max_rois": 4, "temporal_votes": 3, "preprocess": "auto"},
    ),
    (
        "ROI / Smiley",
        "victim_overlay",
        "Victim Overlay",
        [("Img", "image"), ("Contours", "contours"), ("CNN", "text"), ("Cognitive", "text")],
        [("Annotated", "image")],
        {},
    ),
    (
        "Enhance",
        "undistort",
        "Undistort (Calib)",
        [("In", "image")],
        [("Out", "image")],
        {"balance": 0.5, "fov_scale": 1.0, "model": 0},  # model: 0=Fisheye (KB), 1=Pinhole
    ),
]

NODE_CATALOG_MAP = {item[1]: item for item in NODE_CATALOG}


class VisionGraph:
    """Directed acyclic graph of OpenCV processing blocks."""

    def __init__(self) -> None:
        self.nodes: dict[int, VisionNode] = {}
        self.links: dict[int, VisionLink] = {}
        self._next_node_id: int = 1
        self._next_pin_id: int = 100
        self._next_link_id: int = 10000
        self.node_previews: dict[int, np.ndarray] = {}
        self.last_roi_count: int = 0
        self.last_rois: list[dict[str, Any]] = []
        self.active_calib: Any = None
        self._undistort_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._onnx_cache: dict[str, tuple[float, Any, list[str], int]] = {}
        self.last_total_ms: float = 0.0
        self.needs_pos_init: bool = True
        self.graph_version: int = 1
        self._last_eval_key: tuple[int, int] | None = None
        self._last_output_bgr: np.ndarray | None = None
        self.last_detection: tuple[str, float] | None = None

    def mark_dirty(self) -> None:
        self.graph_version += 1
        self._last_eval_key = None

    def add_node(self, op: str, pos: tuple[float, float] = (0.0, 0.0)) -> VisionNode:
        spec = NODE_CATALOG_MAP[op]
        _, _, title, in_specs, out_specs, default_params = spec
        nid = self._next_node_id
        self._next_node_id += 1
        inputs = []
        for name, ptype in in_specs:
            inputs.append(PinDef(self._next_pin_id, name, "in", ptype))
            self._next_pin_id += 1
        outputs = []
        for name, ptype in out_specs:
            outputs.append(PinDef(self._next_pin_id, name, "out", ptype))
            self._next_pin_id += 1
        node = VisionNode(
            id=nid,
            op=op,
            title=title,
            pos=[float(pos[0]), float(pos[1])],
            params=dict(default_params),
            inputs=inputs,
            outputs=outputs,
        )
        self.nodes[nid] = node
        self.needs_pos_init = True
        self.mark_dirty()
        return node

    def remove_node(self, node_id: int) -> None:
        if node_id not in self.nodes:
            return
        del self.nodes[node_id]
        to_del = [lid for lid, lk in self.links.items() if lk.src_node == node_id or lk.dst_node == node_id]
        for lid in to_del:
            del self.links[lid]
        self.node_previews.pop(node_id, None)
        self.mark_dirty()

    def find_pin(self, pin_id: int) -> tuple[VisionNode, PinDef] | None:
        for node in self.nodes.values():
            for p in node.inputs:
                if p.id == pin_id:
                    return node, p
            for p in node.outputs:
                if p.id == pin_id:
                    return node, p
        return None

    def would_create_cycle(self, src_node_id: int, dst_node_id: int) -> bool:
        """Return True if adding src_node_id -> dst_node_id would create a cycle."""
        if src_node_id == dst_node_id:
            return True
        adj: dict[int, list[int]] = {}
        for lk in self.links.values():
            adj.setdefault(lk.src_node, []).append(lk.dst_node)
        stack = [dst_node_id]
        visited: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur == src_node_id:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(adj.get(cur, ()))
        return False

    def add_link(self, pin_a: int, pin_b: int) -> VisionLink | None:
        found_a = self.find_pin(pin_a)
        found_b = self.find_pin(pin_b)
        if not found_a or not found_b:
            return None
        node_a, pa = found_a
        node_b, pb = found_b
        if pa.kind == pb.kind or node_a.id == node_b.id:
            return None
        if pa.kind == "in":
            src_node, src_pin, dst_node, dst_pin = node_b, pb, node_a, pa
        else:
            src_node, src_pin, dst_node, dst_pin = node_a, pa, node_b, pb
        if not (src_pin.pin_type == dst_pin.pin_type or {src_pin.pin_type, dst_pin.pin_type} <= {"image", "mask"}):
            return None
        if self.would_create_cycle(src_node.id, dst_node.id):
            return None
        # Replace any existing link into dst_pin (single-input pins)
        for lid in [k for k, lk in self.links.items() if lk.dst_pin == dst_pin.id]:
            del self.links[lid]
        lid = self._next_link_id
        self._next_link_id += 1
        lk = VisionLink(lid, src_node.id, src_pin.id, dst_node.id, dst_pin.id)
        self.links[lid] = lk
        self.mark_dirty()
        return lk

    def remove_link(self, link_id: int) -> None:
        if self.links.pop(link_id, None) is not None:
            self.mark_dirty()

    def get_source_mode(self) -> int:
        for n in self.nodes.values():
            if n.op == "source":
                return int(n.params.get("source_mode", 0))
        return 0

    def set_source_mode(self, mode: int) -> None:
        for n in self.nodes.values():
            if n.op == "source" and int(n.params.get("source_mode", 0)) != int(mode):
                n.params["source_mode"] = int(mode)
                self.mark_dirty()

    def _topo_order(self) -> list[int]:
        adj: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        indeg: dict[int, int] = {nid: 0 for nid in self.nodes}
        for lk in self.links.values():
            if lk.src_node in self.nodes and lk.dst_node in self.nodes:
                adj[lk.src_node].append(lk.dst_node)
                indeg[lk.dst_node] += 1
        q = [nid for nid, d in indeg.items() if d == 0]
        order: list[int] = []
        while q:
            q.sort(key=lambda nid: (1 if self.nodes[nid].op in ("cognitive_rings", "output") else 0, nid))
            u = q.pop(0)
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        return order

    def evaluate(self, src_bgr: np.ndarray) -> np.ndarray:
        """Evaluate the graph on src_bgr (H,W,3 uint8) and return output BGR image."""
        if src_bgr is None or not isinstance(src_bgr, np.ndarray) or src_bgr.size == 0:
            return np.zeros((64, 64, 3), dtype=np.uint8)
        t0_all = time.perf_counter()
        pin_values: dict[int, Any] = {}
        self.node_previews.clear()
        self.last_roi_count = 0
        self.last_rois.clear()
        self.last_detection = None

        # Map dst_pin -> src_pin
        in_map: dict[int, int] = {lk.dst_pin: lk.src_pin for lk in self.links.values()}

        def get_in(node: VisionNode, idx: int) -> Any:
            if idx >= len(node.inputs):
                return None
            sp = in_map.get(node.inputs[idx].id)
            return pin_values.get(sp) if sp is not None else None

        output_img: np.ndarray | None = None
        for nid in self._topo_order():
            node = self.nodes[nid]
            t0 = time.perf_counter()
            preview: np.ndarray | None = None
            node.last_info = ""
            try:
                if node.bypass and node.inputs and node.outputs:
                    passthru = get_in(node, 0)
                    if passthru is not None:
                        pin_values[node.outputs[0].id] = passthru
                        if isinstance(passthru, np.ndarray):
                            preview = passthru
                        node.last_info = "BYPASS"
                else:
                    preview = self._eval_node(node, src_bgr, get_in, pin_values)
                if node.op == "output" and preview is not None:
                    output_img = preview
            except Exception as exc:
                node.last_info = f"Err: {str(exc)[:28]}"
            node.last_ms = (time.perf_counter() - t0) * 1000.0
            if preview is not None:
                self.node_previews[nid] = _ensure_bgr(preview)

        if output_img is None:
            # Fallback to last preview or source
            for nid in reversed(self._topo_order()):
                if nid in self.node_previews:
                    output_img = self.node_previews[nid]
                    break
        if output_img is None:
            output_img = src_bgr
        self.last_total_ms = (time.perf_counter() - t0_all) * 1000.0
        out_bgr = _ensure_bgr(output_img)
        self._last_output_bgr = out_bgr
        return out_bgr

    def is_cache_valid(self, frame_key: int) -> bool:
        return self._last_eval_key == (frame_key, self.graph_version) and self._last_output_bgr is not None

    def evaluate_cached(self, src_bgr: np.ndarray, frame_key: int) -> tuple[np.ndarray, bool]:
        """Evaluate only if frame_key or graph_version changed. Returns (output_bgr, was_recomputed)."""
        if self.is_cache_valid(frame_key) and self._last_output_bgr is not None:
            return self._last_output_bgr, False
        out = self.evaluate(src_bgr)
        self._last_eval_key = (frame_key, self.graph_version)
        return out, True

    def _eval_node(
        self,
        node: VisionNode,
        src_bgr: np.ndarray,
        get_in: Any,
        pin_values: dict[int, Any],
    ) -> np.ndarray | None:
        op = node.op
        p = node.params

        if op == "source":
            img = src_bgr.copy()
            pin_values[node.outputs[0].id] = img
            return img

        if op == "output":
            img = get_in(node, 0)
            if img is None:
                return None
            out = _ensure_bgr(img)
            return out

        if op == "grayscale":
            img = get_in(node, 0)
            if img is None:
                return None
            if img.ndim == 2:
                out = img
            else:
                m = int(p.get("mode", 0))
                if m == 1:
                    out = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
                elif m == 2:
                    out = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
                elif m == 3:
                    out = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
                elif m == 4:
                    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
                    out = cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))
                else:
                    out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "color_convert":
            img = get_in(node, 0)
            if img is None:
                return None
            bgr = _ensure_bgr(img)
            sp = int(p.get("space", 0))
            code = [cv2.COLOR_BGR2HSV, cv2.COLOR_BGR2LAB, cv2.COLOR_BGR2YCrCb][sp % 3]
            out = cv2.cvtColor(bgr, code)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "channel_split":
            img = get_in(node, 0)
            if img is None:
                return None
            ch = int(p.get("channel", 0))
            out = img if img.ndim == 2 else img[:, :, min(ch, img.shape[2] - 1)]
            pin_values[node.outputs[0].id] = out
            return out

        if op == "clahe":
            img = get_in(node, 0)
            if img is None:
                return None
            clip = max(0.1, float(p.get("clip_limit", 2.5)))
            grid = max(2, int(p.get("tile_grid", 8)))
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
            if img.ndim == 2:
                out = clahe.apply(img)
            else:
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "blur":
            img = get_in(node, 0)
            if img is None:
                return None
            k = max(1, int(p.get("ksize", 5)) | 1)
            method = int(p.get("method", 0))
            if method == 1:
                out = cv2.medianBlur(img, k)
            elif method == 2:
                sig = max(1.0, float(p.get("sigma", 1.2)) * 25.0)
                out = cv2.bilateralFilter(img, k, sig, sig)
            else:
                sig = float(p.get("sigma", 1.2))
                out = cv2.GaussianBlur(img, (k, k), sig)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "sharpen":
            img = get_in(node, 0)
            if img is None:
                return None
            k = max(3, int(p.get("radius", 3)) | 1)
            amt = float(p.get("amount", 1.2))
            blurred = cv2.GaussianBlur(img, (k, k), 0)
            out = cv2.addWeighted(img, 1.0 + amt, blurred, -amt, 0)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "normalize":
            img = get_in(node, 0)
            if img is None:
                return None
            if bool(p.get("minmax", True)):
                out = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
            else:
                out = cv2.convertScaleAbs(img, alpha=float(p.get("alpha", 1.2)), beta=float(p.get("beta", 0.0)))
            pin_values[node.outputs[0].id] = out
            return out

        if op == "threshold":
            img = get_in(node, 0)
            if img is None:
                return None
            gray = _ensure_gray(img)
            mode = int(p.get("mode", 3))
            th = int(p.get("thresh", 120))
            flags = [
                cv2.THRESH_BINARY,
                cv2.THRESH_BINARY_INV,
                cv2.THRESH_BINARY | cv2.THRESH_OTSU,
                cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
                cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE,
                cv2.THRESH_BINARY_INV | cv2.THRESH_TRIANGLE,
            ][mode % 6]
            val, out = cv2.threshold(gray, th, 255, flags)
            node.last_info = f"T={int(val)}"
            pin_values[node.outputs[0].id] = out
            return out

        if op == "adaptive_thresh":
            img = get_in(node, 0)
            if img is None:
                return None
            gray = _ensure_gray(img)
            method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if int(p.get("method", 1)) == 1 else cv2.ADAPTIVE_THRESH_MEAN_C
            bsize = max(3, int(p.get("block_size", 21)) | 1)
            cval = int(p.get("c_val", 6))
            ttype = cv2.THRESH_BINARY_INV if bool(p.get("invert", True)) else cv2.THRESH_BINARY
            out = cv2.adaptiveThreshold(gray, 255, method, ttype, bsize, cval)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "hsv_range":
            img = get_in(node, 0)
            if img is None:
                return None
            hsv = cv2.cvtColor(_ensure_bgr(img), cv2.COLOR_BGR2HSV)
            lo = np.array([int(p.get("h_min", 0)), int(p.get("s_min", 0)), int(p.get("v_min", 0))], dtype=np.uint8)
            hi = np.array([int(p.get("h_max", 179)), int(p.get("s_max", 255)), int(p.get("v_max", 255))], dtype=np.uint8)
            out = cv2.inRange(hsv, lo, hi)
            if bool(p.get("invert", False)):
                out = cv2.bitwise_not(out)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "morphology":
            mask = get_in(node, 0)
            if mask is None:
                return None
            m = _ensure_gray(mask)
            op_idx = int(p.get("op", 1))
            mop = [
                cv2.MORPH_OPEN,
                cv2.MORPH_CLOSE,
                cv2.MORPH_ERODE,
                cv2.MORPH_DILATE,
                cv2.MORPH_GRADIENT,
                cv2.MORPH_TOPHAT,
                cv2.MORPH_BLACKHAT,
            ][op_idx % 7]
            shape = cv2.MORPH_ELLIPSE if int(p.get("shape", 1)) == 1 else cv2.MORPH_RECT
            k = max(1, int(p.get("ksize", 3)) | 1)
            iters = max(1, int(p.get("iterations", 1)))
            ker = cv2.getStructuringElement(shape, (k, k))
            out = cv2.morphologyEx(m, mop, ker, iterations=iters)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "canny":
            img = get_in(node, 0)
            if img is None:
                return None
            gray = _ensure_gray(img)
            t1 = int(p.get("t1", 50))
            t2 = int(p.get("t2", 150))
            ap = int(p.get("aperture", 3))
            if ap not in (3, 5, 7):
                ap = 3
            out = cv2.Canny(gray, t1, t2, apertureSize=ap)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "sobel_laplacian":
            img = get_in(node, 0)
            if img is None:
                return None
            gray = _ensure_gray(img)
            k = max(1, int(p.get("ksize", 3)) | 1)
            if int(p.get("method", 0)) == 1:
                lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=min(k, 7))
                out = cv2.convertScaleAbs(lap)
            else:
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=min(k, 7))
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=min(k, 7))
                mag = cv2.magnitude(gx, gy)
                out = np.clip(mag, 0, 255).astype(np.uint8)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "bitwise":
            a = get_in(node, 0)
            b = get_in(node, 1)
            if a is None:
                return None
            if b is None:
                pin_values[node.outputs[0].id] = a
                return a
            op_idx = int(p.get("op", 0))
            if op_idx == 0:
                abgr = _ensure_bgr(a)
                m = _ensure_gray(b)
                out = cv2.bitwise_and(abgr, abgr, mask=m)
            elif op_idx == 5:
                m = _ensure_gray(b)
                out = np.full_like(a, 255)
                out[m > 0] = a[m > 0]
            else:
                ag = _ensure_bgr(a)
                bg = _ensure_bgr(b)
                if op_idx == 1:
                    out = cv2.bitwise_and(ag, bg)
                elif op_idx == 2:
                    out = cv2.bitwise_or(ag, bg)
                elif op_idx == 3:
                    out = cv2.bitwise_xor(ag, bg)
                else:
                    out = cv2.subtract(ag, bg)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "and_gate":
            a = get_in(node, 0)
            b = get_in(node, 1)
            if a is None and b is None:
                return None
            if a is None or b is None:
                out = _ensure_gray(a if a is not None else b)
            else:
                out = cv2.bitwise_and(_ensure_gray(a), _ensure_gray(b))
            pin_values[node.outputs[0].id] = out
            return out

        if op == "or_gate":
            a = get_in(node, 0)
            b = get_in(node, 1)
            if a is None and b is None:
                return None
            if a is None or b is None:
                out = _ensure_gray(a if a is not None else b)
            else:
                out = cv2.bitwise_or(_ensure_gray(a), _ensure_gray(b))
            pin_values[node.outputs[0].id] = out
            return out

        if op == "not_gate":
            a = get_in(node, 0)
            if a is None:
                return None
            out = cv2.bitwise_not(_ensure_gray(a))
            pin_values[node.outputs[0].id] = out
            return out

        if op == "overlay":
            base = get_in(node, 0)
            mask = get_in(node, 1)
            if base is None:
                return None
            out = _ensure_bgr(base).copy()
            if mask is not None:
                m = _ensure_gray(mask) > 0
                colors = [(40, 220, 80), (220, 220, 40), (40, 220, 240), (60, 60, 240)]
                col = np.array(colors[int(p.get("color_idx", 0)) % 4], dtype=np.float32)
                alpha = float(p.get("alpha", 0.45))
                out[m] = (out[m].astype(np.float32) * (1.0 - alpha) + col * alpha).astype(np.uint8)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "find_contours":
            mask = get_in(node, 0)
            if mask is None:
                return None
            m = _ensure_gray(mask)
            mode_idx = int(p.get("mode", 0))
            rmode = [cv2.RETR_EXTERNAL, cv2.RETR_TREE, cv2.RETR_LIST][mode_idx % 3]
            contours, _ = cv2.findContours(m, rmode, cv2.CHAIN_APPROX_SIMPLE)
            min_a = float(p.get("min_area", 120))
            max_a = float(p.get("max_area", 80000))
            kept = [c for c in contours if min_a <= cv2.contourArea(c) <= max_a]
            node.last_info = f"C={len(kept)}"
            pin_values[node.outputs[0].id] = kept
            vis = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(vis, kept, -1, (0, 220, 255), 2)
            return vis

        if op == "ellipse_filter":
            contours = get_in(node, 0)
            base = get_in(node, 1)
            vis = _ensure_bgr(base).copy() if base is not None else src_bgr.copy()
            mask_out = np.zeros(vis.shape[:2], dtype=np.uint8)
            if contours is None:
                contours = []
            min_a = float(p.get("min_area", 180))
            max_a = float(p.get("max_area", 45000))
            min_asp = float(p.get("min_aspect", 0.55))
            max_asp = float(p.get("max_aspect", 1.80))
            min_circ = float(p.get("min_circularity", 0.45))
            min_sol = float(p.get("min_solidity", 0.65))

            kept: list[np.ndarray] = []
            for c in contours:
                if len(c) < 5:
                    continue
                area = cv2.contourArea(c)
                if not (min_a <= area <= max_a):
                    continue
                perim = cv2.arcLength(c, True)
                if perim <= 1e-3:
                    continue
                circ = 4.0 * math.pi * area / (perim * perim)
                if circ < min_circ:
                    continue
                hull = cv2.convexHull(c)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 1e-3 else 0.0
                if solidity < min_sol:
                    continue
                ellipse = cv2.fitEllipse(c)
                (cx, cy), (w, h), angle = ellipse
                if w <= 1.0 or h <= 1.0:
                    continue
                asp = min(w, h) / max(w, h)
                if not (min_asp <= asp <= max_asp):
                    continue
                ell_area = math.pi * (w * 0.5) * (h * 0.5)
                ell_fill = area / ell_area if ell_area > 1e-3 else 0.0
                if not (float(p.get("min_ell_fill", 0.70)) <= ell_fill <= float(p.get("max_ell_fill", 1.30))):
                    continue
                kept.append(c)
                cv2.ellipse(mask_out, ellipse, 255, -1)
                x, y, bw, bh = cv2.boundingRect(c)
                pad = 6
                y0, y1 = max(0, y - pad), min(src_bgr.shape[0], y + bh + pad)
                x0, x1 = max(0, x - pad), min(src_bgr.shape[1], x + bw + pad)
                self.last_rois.append({
                    "cx": float(cx), "cy": float(cy), "area": float(area),
                    "aspect": float(asp), "circ": float(circ), "sol": float(solidity),
                    "bbox": (int(x), int(y), int(x + bw), int(y + bh)),
                    "crop": src_bgr[y0:y1, x0:x1].copy(),
                })
                if bool(p.get("draw_ellipse", True)):
                    cv2.ellipse(vis, ellipse, (60, 255, 110), 2)
                if bool(p.get("draw_bbox", True)):
                    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 200, 40), 1)
                if bool(p.get("draw_center", True)):
                    cv2.circle(vis, (int(cx), int(cy)), 3, (40, 80, 255), -1)

            kept.sort(key=cv2.contourArea, reverse=True)
            self.last_rois.sort(key=lambda r: r["area"], reverse=True)
            self.last_rois = self.last_rois[:6]
            self.last_roi_count = len(kept)
            node.last_info = f"ROI={len(kept)}"
            pin_values[node.outputs[0].id] = vis
            pin_values[node.outputs[1].id] = kept
            pin_values[node.outputs[2].id] = mask_out
            return vis

        if op == "hough_circles":
            img = get_in(node, 0)
            if img is None:
                return None
            gray = _ensure_gray(img)
            vis = _ensure_bgr(img).copy()
            circles = cv2.HoughCircles(
                gray,
                cv2.HOUGH_GRADIENT,
                dp=max(1.0, float(p.get("dp", 1.2))),
                minDist=max(4, int(p.get("min_dist", 28))),
                param1=max(10, float(p.get("param1", 100))),
                param2=max(5, float(p.get("param2", 32))),
                minRadius=max(2, int(p.get("min_radius", 8))),
                maxRadius=max(4, int(p.get("max_radius", 110))),
            )
            cnt = 0
            if circles is not None:
                pts = np.round(circles[0, :]).astype(int)
                cnt = len(pts)
                for cx, cy, r in pts:
                    cv2.circle(vis, (cx, cy), r, (60, 255, 110), 2)
                    cv2.circle(vis, (cx, cy), 2, (40, 80, 255), -1)
            self.last_roi_count = cnt
            node.last_info = f"Circ={cnt}"
            pin_values[node.outputs[0].id] = vis
            return vis

        if op == "gamma":
            img = get_in(node, 0)
            if img is None:
                return None
            gam = max(0.1, float(p.get("gamma", 1.0)))
            gain = max(0.1, float(p.get("gain", 1.0)))
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** (1.0 / gam)) * 255.0 * gain, 0, 255).astype(np.uint8)
            out = cv2.LUT(img, lut)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "hist_eq":
            img = get_in(node, 0)
            if img is None:
                return None
            if img.ndim == 2:
                out = cv2.equalizeHist(img)
            elif int(p.get("mode", 0)) == 0:
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
                out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                out = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            pin_values[node.outputs[0].id] = out
            return out

        if op == "lab_range":
            img = get_in(node, 0)
            if img is None:
                return None
            lab = cv2.cvtColor(_ensure_bgr(img), cv2.COLOR_BGR2LAB)
            lo = np.array([int(p.get("l_min", 0)), int(p.get("a_min", 0)), int(p.get("b_min", 0))], dtype=np.uint8)
            hi = np.array([int(p.get("l_max", 255)), int(p.get("a_max", 255)), int(p.get("b_max", 255))], dtype=np.uint8)
            out = cv2.inRange(lab, lo, hi)
            if bool(p.get("invert", False)):
                out = cv2.bitwise_not(out)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "fill_holes":
            mask = get_in(node, 0)
            if mask is None:
                return None
            m = _ensure_gray(mask)
            h_m, w_m = m.shape
            padded = np.zeros((h_m + 2, w_m + 2), np.uint8)
            padded[1:-1, 1:-1] = m
            ff = np.zeros((h_m + 4, w_m + 4), np.uint8)
            flood = padded.copy()
            cv2.floodFill(flood, ff, (0, 0), 255)
            out = m | cv2.bitwise_not(flood[1:-1, 1:-1])
            pin_values[node.outputs[0].id] = out
            return out

        if op == "blob_filter":
            mask = get_in(node, 0)
            if mask is None:
                return None
            m = _ensure_gray(mask)
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            min_a = int(p.get("min_area", 80))
            max_a = int(p.get("max_area", 60000))
            areas = stats[1:, cv2.CC_STAT_AREA]
            valid = (areas >= min_a) & (areas <= max_a)
            lut = np.zeros(n_lbl, dtype=np.uint8)
            lut[1:][valid] = 255
            kept_b = int(np.count_nonzero(valid))
            out = lut[labels]
            node.last_info = f"B={kept_b}"
            pin_values[node.outputs[0].id] = out
            return out

        if op == "convex_hull":
            contours = get_in(node, 0)
            if contours is None:
                return None
            hulls = [cv2.convexHull(c) for c in contours]
            vis = np.zeros((src_bgr.shape[0], src_bgr.shape[1]), dtype=np.uint8)
            cv2.drawContours(vis, hulls, -1, 255, -1)
            node.last_info = f"H={len(hulls)}"
            pin_values[node.outputs[0].id] = hulls
            pin_values[node.outputs[1].id] = vis
            return vis

        if op == "distance_transform":
            mask = get_in(node, 0)
            if mask is None:
                return None
            m = _ensure_gray(mask)
            dist_type = cv2.DIST_L2 if int(p.get("metric", 0)) == 0 else cv2.DIST_L1
            dt = cv2.distanceTransform(m, dist_type, 5)
            out = cv2.normalize(dt, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "symmetry_score":
            contours = get_in(node, 0)
            base = get_in(node, 1)
            vis = _ensure_bgr(base).copy() if base is not None else src_bgr.copy()
            gray_src = _ensure_gray(src_bgr)
            if contours is None:
                contours = []
            min_a = float(p.get("min_area", 180))
            max_a = float(p.get("max_area", 45000))
            min_asp = float(p.get("min_aspect", 0.55))
            min_circ = float(p.get("min_circ", 0.45))
            min_c = float(p.get("min_inner_contrast", 14.0))
            kept_s: list[np.ndarray] = []
            for c in contours:
                if len(c) < 5:
                    continue
                area = cv2.contourArea(c)
                if not (min_a <= area <= max_a):
                    continue
                perim = cv2.arcLength(c, True)
                circ = 4.0 * math.pi * area / (perim * perim) if perim > 1e-3 else 0.0
                if circ < min_circ:
                    continue
                ellipse = cv2.fitEllipse(c)
                (cx, cy), (w, h), _ = ellipse
                if w <= 2.0 or h <= 2.0:
                    continue
                asp = min(w, h) / max(w, h)
                if asp < min_asp:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                patch = gray_src[max(0, y):min(gray_src.shape[0], y + bh), max(0, x):min(gray_src.shape[1], x + bw)]
                if patch.size == 0 or float(np.std(patch)) < min_c:
                    continue
                kept_s.append(c)
                if len(self.last_rois) < 6:
                    self.last_rois.append({
                        "cx": float(cx), "cy": float(cy), "area": float(area),
                        "aspect": float(asp), "circ": float(circ), "sol": float(np.std(patch)),
                        "bbox": (int(x), int(y), int(x + bw), int(y + bh)),
                        "crop": src_bgr[max(0, y - 4):min(src_bgr.shape[0], y + bh + 4), max(0, x - 4):min(src_bgr.shape[1], x + bw + 4)].copy(),
                    })
                cv2.ellipse(vis, ellipse, (60, 255, 110), 2)
                cv2.putText(vis, f"{circ:.2f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 255, 110), 1)
            self.last_roi_count = len(kept_s)
            node.last_info = f"Sym={len(kept_s)}"
            pin_values[node.outputs[0].id] = vis
            pin_values[node.outputs[1].id] = kept_s
            return vis

        if op == "roi_crop":
            contours = get_in(node, 0)
            base = get_in(node, 1)
            img_ref = base if base is not None else src_bgr
            if not contours:
                node.last_info = "No ROI"
                out = np.zeros((64, 64), dtype=np.uint8) if img_ref.ndim == 2 else np.zeros((64, 64, 3), dtype=np.uint8)
                pin_values[node.outputs[0].id] = out
                return out
            sorted_c = sorted(contours, key=cv2.contourArea, reverse=True)
            if self.last_roi_count == 0:
                self.last_roi_count = len(sorted_c)
                for c_r in sorted_c[:6]:
                    rx, ry, rbw, rbh = cv2.boundingRect(c_r)
                    self.last_rois.append({
                        "cx": float(rx + rbw * 0.5),
                        "cy": float(ry + rbh * 0.5),
                        "area": float(cv2.contourArea(c_r)),
                        "aspect": float(rbw) / max(float(rbh), 1.0),
                        "circ": 1.0,
                        "sol": 1.0,
                        "bbox": (int(rx), int(ry), int(rx + rbw), int(ry + rbh)),
                        "crop": src_bgr[max(0, ry - 4) : min(src_bgr.shape[0], ry + rbh + 4), max(0, rx - 4) : min(src_bgr.shape[1], rx + rbw + 4)].copy(),
                    })
            idx = min(max(0, int(p.get("index", 0))), len(sorted_c) - 1)
            pad = max(0, int(p.get("pad", 6)))
            x, y, bw, bh = cv2.boundingRect(sorted_c[idx])
            if bool(p.get("square_pad", True)):
                side = max(bw, bh) + 2 * pad
                cx_r, cy_r = x + bw * 0.5, y + bh * 0.5
                sx0 = int(round(cx_r - side * 0.5))
                sy0 = int(round(cy_r - side * 0.5))
                sx1, sy1 = sx0 + side, sy0 + side
                ix0, iy0 = max(0, sx0), max(0, sy0)
                ix1, iy1 = min(img_ref.shape[1], sx1), min(img_ref.shape[0], sy1)
                sub = img_ref[iy0:iy1, ix0:ix1]
                if sub.size == 0 or (ix0 == sx0 and iy0 == sy0 and ix1 == sx1 and iy1 == sy1):
                    crop = sub
                else:
                    fill_v = 255 if img_ref.ndim == 2 else (255, 255, 255)
                    crop = cv2.copyMakeBorder(
                        sub, iy0 - sy0, sy1 - iy1, ix0 - sx0, sx1 - ix1,
                        cv2.BORDER_CONSTANT, value=fill_v,
                    )
            else:
                y0, y1 = max(0, y - pad), min(img_ref.shape[0], y + bh + pad)
                x0, x1 = max(0, x - pad), min(img_ref.shape[1], x + bw + pad)
                crop = img_ref[y0:y1, x0:x1]
            if crop.size == 0:
                node.last_info = "Empty"
                pin_values[node.outputs[0].id] = img_ref
                return img_ref
            node.last_info = f"{crop.shape[1]}x{crop.shape[0]}"
            if bool(p.get("fit_view", False)):
                out = cv2.resize(crop, (img_ref.shape[1], img_ref.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                out = crop.copy()
            pin_values[node.outputs[0].id] = out
            return out

        if op == "pad_square":
            img_in = get_in(node, 0)
            if img_in is None:
                return None
            h, w = img_in.shape[:2]
            if h == w:
                out = img_in
            else:
                side = max(h, w)
                val = (255, 0, 128)[max(0, min(2, int(p.get("color", 0))))]
                shape = (side, side) if img_in.ndim == 2 else (side, side, img_in.shape[2])
                out = np.full(shape, val, dtype=img_in.dtype)
                y0 = (side - h) // 2
                x0 = (side - w) // 2
                out[y0 : y0 + h, x0 : x0 + w] = img_in
            node.last_info = f"{out.shape[1]}x{out.shape[0]}"
            pin_values[node.outputs[0].id] = out
            return out

        if op == "resize":
            img_in = get_in(node, 0)
            if img_in is None:
                return None
            preset = int(p.get("preset", 1))
            if preset == 0:
                tw, th = 32, 32
            elif preset == 1:
                tw, th = 64, 64
            elif preset == 2:
                tw, th = 128, 128
            else:
                tw = max(8, int(p.get("width", 64)))
                th = max(8, int(p.get("height", 64)))
            ih, iw = img_in.shape[:2]
            interp_idx = int(p.get("interp", 0))
            if interp_idx == 1:
                interp = cv2.INTER_NEAREST
            elif interp_idx == 2:
                interp = cv2.INTER_LINEAR
            elif interp_idx == 3:
                interp = cv2.INTER_AREA
            elif interp_idx == 4:
                interp = cv2.INTER_CUBIC
            else:
                interp = cv2.INTER_AREA if (iw >= tw and ih >= th) else cv2.INTER_LINEAR
            out = cv2.resize(img_in, (tw, th), interpolation=interp)
            node.last_info = f"{tw}x{th}"
            pin_values[node.outputs[0].id] = out
            return out

        if op == "undistort":
            img_in = get_in(node, 0)
            if img_in is None:
                return None
            h, w = img_in.shape[:2]
            cal = self.active_calib
            fov_deg = float(getattr(cal, "fov_deg", 160.0))
            k1 = float(getattr(cal, "k1", -0.042))
            k2 = float(getattr(cal, "k2", 0.012))
            k3 = float(getattr(cal, "k3", -0.004))
            k4 = float(getattr(cal, "k4", 0.001))
            cx_n = float(getattr(cal, "cx_norm", 0.5))
            cy_n = float(getattr(cal, "cy_norm", 0.5))
            asp = float(getattr(cal, "aspect_ratio", 1.0))
            fx_n = float(getattr(cal, "fx_norm", 0.0))
            fy_n = float(getattr(cal, "fy_norm", 0.0))
            bal = max(0.0, min(1.0, float(p.get("balance", 0.5))))
            fsc = max(0.3, min(2.0, float(p.get("fov_scale", 1.0))))
            mod = int(p.get("model", 0))
            ckey = (w, h, round(fov_deg, 3), round(k1, 6), round(k2, 6), round(k3, 6), round(k4, 6), round(cx_n, 4), round(cy_n, 4), round(asp, 4), round(fx_n, 5), round(fy_n, 5), round(bal, 3), round(fsc, 3), mod)
            maps = self._undistort_cache.get(ckey)
            if maps is None:
                if fx_n > 0.0 and fy_n > 0.0:
                    fx_px, fy_px = fx_n * w, fy_n * h
                else:
                    fy_px = (w * 0.5) / max(math.tan(math.radians(fov_deg * 0.5)), 1e-4)
                    fx_px = fy_px * asp
                k_mat = np.array(
                    [[fx_px, 0.0, cx_n * w], [0.0, fy_px, cy_n * h], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                d_vec = np.array([k1, k2, k3, k4], dtype=np.float64)
                if mod == 0:
                    new_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                        k_mat, d_vec, (w, h), np.eye(3), balance=bal, fov_scale=fsc
                    )
                    if not np.isfinite(new_k).all() or new_k[0, 0] < 10.0 or new_k[0, 0] > w * 10.0:
                        new_k = k_mat.copy()
                        new_k[0, 0] /= fsc
                        new_k[1, 1] /= fsc
                    m1, m2 = cv2.fisheye.initUndistortRectifyMap(
                        k_mat, d_vec, np.eye(3), new_k, (w, h), cv2.CV_16SC2
                    )
                else:
                    new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, d_vec, (w, h), bal, (w, h))
                    if not np.isfinite(new_k).all() or new_k[0, 0] < 10.0:
                        new_k = k_mat.copy()
                    m1, m2 = cv2.initUndistortRectifyMap(k_mat, d_vec, None, new_k, (w, h), cv2.CV_16SC2)
                self._undistort_cache[ckey] = (m1, m2)
                maps = (m1, m2)
            out = cv2.remap(img_in, maps[0], maps[1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            node.last_info = f"FOV={fov_deg:.0f}"
            pin_values[node.outputs[0].id] = out
            return out

        if op == "invert":
            img_in = get_in(node, 0)
            if img_in is None:
                return None
            out = cv2.bitwise_not(img_in)
            pin_values[node.outputs[0].id] = out
            return out

        if op == "smiley_32x32":
            contours = get_in(node, 0)
            img_in = get_in(node, 1)
            gray_ref = _ensure_gray(img_in) if img_in is not None else _ensure_gray(src_bgr)
            sz_map = (32, 64, 128)
            tsz = sz_map[max(0, min(2, int(p.get("size", 0))))]
            if not contours:
                node.last_info = "No ROI"
                out = np.zeros((tsz, tsz), dtype=np.uint8)
                pin_values[node.outputs[0].id] = out
                return out

            # Sort contours by area descending so index=0 picks the primary smiley
            sorted_c = sorted(contours, key=cv2.contourArea, reverse=True)
            if self.last_roi_count == 0:
                self.last_roi_count = len(sorted_c)
                for c_r in sorted_c[:6]:
                    rx, ry, rbw, rbh = cv2.boundingRect(c_r)
                    self.last_rois.append({
                        "cx": float(rx + rbw * 0.5),
                        "cy": float(ry + rbh * 0.5),
                        "area": float(cv2.contourArea(c_r)),
                        "aspect": float(rbw) / max(float(rbh), 1.0),
                        "circ": 1.0,
                        "sol": 1.0,
                        "bbox": (int(rx), int(ry), int(rx + rbw), int(ry + rbh)),
                        "crop": src_bgr[max(0, ry - 4) : min(src_bgr.shape[0], ry + rbh + 4), max(0, rx - 4) : min(src_bgr.shape[1], rx + rbw + 4)].copy(),
                    })
            idx = min(max(0, int(p.get("index", 0))), len(sorted_c) - 1)
            pad = max(0, int(p.get("pad", 4)))
            x, y, bw, bh = cv2.boundingRect(sorted_c[idx])
            if bool(p.get("square_pad", True)):
                side = max(bw, bh) + 2 * pad
                cx_r, cy_r = x + bw * 0.5, y + bh * 0.5
                x0 = max(0, int(round(cx_r - side * 0.5)))
                y0 = max(0, int(round(cy_r - side * 0.5)))
                x1 = min(gray_ref.shape[1], int(round(cx_r + side * 0.5)))
                y1 = min(gray_ref.shape[0], int(round(cy_r + side * 0.5)))
            else:
                x0, y0 = max(0, x - pad), max(0, y - pad)
                x1, y1 = min(gray_ref.shape[1], x + bw + pad), min(gray_ref.shape[0], y + bh + pad)

            crop = gray_ref[y0:y1, x0:x1]
            if crop.size == 0:
                out = np.zeros((tsz, tsz), dtype=np.uint8)
                node.last_info = "Empty"
                pin_values[node.outputs[0].id] = out
                return out

            interp = cv2.INTER_AREA if min(crop.shape[:2]) >= tsz else cv2.INTER_LINEAR
            scaled = cv2.resize(crop, (tsz, tsz), interpolation=interp)
            # Local contrast enhancement inside the ROI crop prevents dark-circle collapse
            scaled = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(scaled)
            mode = int(p.get("mode", 2))
            if mode == 1:
                _, out = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            elif mode == 2:
                out = cv2.adaptiveThreshold(scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 9, 2)
            else:
                out = scaled
            if bool(p.get("invert", False)):
                out = cv2.bitwise_not(out)
            node.last_info = f"{tsz}x{tsz} OK"
            pin_values[node.outputs[0].id] = out
            return out

        if op == "smiley_algo":
            img_in = get_in(node, 0)
            if img_in is None:
                return None
            g32 = _ensure_gray(img_in)
            if g32.shape != (32, 32):
                g32 = cv2.resize(g32, (32, 32), interpolation=cv2.INTER_AREA)
            _, bw = cv2.threshold(g32, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            if bool(p.get("invert", True)):
                bw = cv2.bitwise_not(bw)

            # Upper-half eye check (y=7..17)
            eyes_l = bw[7:17, 6:16]
            eyes_r = bw[7:17, 16:26]
            l_cnt = int(np.count_nonzero(eyes_l))
            r_cnt = int(np.count_nonzero(eyes_r))
            mouth = bw[17:25, 9:23]
            ys, xs = np.where(mouth > 0)

            label = "fake/none"
            if l_cnt >= 2 and r_cnt >= 2 and 0.3 <= (l_cnt / max(r_cnt, 1)) <= 3.3 and len(xs) >= 5:
                span = int(xs.max() - xs.min())
                if span >= 6:
                    x0, x1 = int(xs.min()), int(xs.max())
                    t1 = x0 + span * 0.33
                    t2 = x0 + span * 0.67
                    ends_y = ys[(xs <= t1) | (xs >= t2)]
                    mid_y = ys[(xs > t1) & (xs < t2)]
                    if len(ends_y) > 0 and len(mid_y) > 0:
                        diff = float(np.mean(mid_y) - np.mean(ends_y))
                        ct = float(p.get("curve_thresh", 0.85))
                        if diff > ct:
                            label = "happy"
                        elif diff < -ct:
                            label = "sad"
                        else:
                            label = "neutral"

            vis = cv2.resize(_ensure_bgr(g32), (128, 128), interpolation=cv2.INTER_NEAREST)
            col = (60, 240, 100) if label in ("happy", "sad", "neutral") else (60, 80, 240)
            cv2.putText(vis, label.upper(), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            node.last_info = label.upper()
            if label in ("happy", "sad", "neutral") and self.last_detection is None:
                self.last_detection = (label, 0.85)
            pin_values[node.outputs[0].id] = vis
            return vis

        if op == "cognitive_rings":
            img_in = get_in(node, 0)
            bgr = _ensure_bgr(img_in) if img_in is not None else src_bgr
            contours = get_in(node, 1)
            cnn_txt_in = get_in(node, 2)
            ih, iw = bgr.shape[:2]
            vis = bgr.copy()
            has_onnx = any(n.op == "onnx_classifier" for n in self.nodes.values())
            is_cog = False
            if isinstance(cnn_txt_in, str) and cnn_txt_in:
                is_cog = "cognitive" in cnn_txt_in.lower() and not cnn_txt_in.startswith("?")
            elif self.last_detection is not None:
                is_cog = self.last_detection[0] == "cognitive"

            if bool(p.get("only_when_cognitive", True)) and (isinstance(cnn_txt_in, str) or has_onnx) and not is_cog:
                cv2.putText(vis, "WAIT: CNN != cognitive", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 150, 150), 1, cv2.LINE_AA)
                node.last_info = "gated"
                pin_values[node.outputs[0].id] = vis
                if len(node.outputs) > 1:
                    pin_values[node.outputs[1].id] = ""
                return vis
            if contours:
                sorted_c = sorted(contours, key=cv2.contourArea, reverse=True)
                idx = min(max(0, int(p.get("index", 0))), len(sorted_c) - 1)
                c = sorted_c[idx]
                fitted = False
                if len(c) >= 5:
                    try:
                        (cx, cy), (w_e, h_e), ang_deg = cv2.fitEllipse(c)
                        rx, ry = max(4.0, w_e * 0.5), max(4.0, h_e * 0.5)
                        ang_rad = math.radians(ang_deg)
                        fitted = True
                    except cv2.error:
                        fitted = False
                if not fitted:
                    (cx, cy), rad = cv2.minEnclosingCircle(c)
                    rx = ry = max(4.0, rad)
                    ang_rad = 0.0
            else:
                cx, cy = iw * 0.5, ih * 0.5
                rx = ry = min(iw, ih) * 0.44
                ang_rad = 0.0

            num_rays = max(4, min(64, int(p.get("num_rays", 16))))
            sat_th = int(p.get("sat_thresh", 55))
            val_blk = int(p.get("val_black", 65))
            cos_a, sin_a = math.cos(ang_rad), math.sin(ang_rad)

            # Crop a tight ROI around the target ellipse so blur/Canny/HSV/median run on ~10-20x fewer pixels
            pad_r = max(rx, ry) * 1.15 + 6.0
            rx0 = max(0, int(math.floor(cx - pad_r)))
            ry0 = max(0, int(math.floor(cy - pad_r)))
            rx1 = min(iw, int(math.ceil(cx + pad_r)) + 1)
            ry1 = min(ih, int(math.ceil(cy + pad_r)) + 1)
            if rx1 - rx0 < 6 or ry1 - ry0 < 6:
                rx0, ry0, rx1, ry1 = 0, 0, iw, ih
            bgr_roi = bgr[ry0:ry1, rx0:rx1]
            rh, rw = bgr_roi.shape[:2]
            hsv_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
            hsv_med = cv2.medianBlur(hsv_roi, 3)

            # 1) Find true perspective-shifted inner ring center via multi-channel Canny edges on ROI
            cx_in, cy_in = cx, cy
            blur_roi = cv2.GaussianBlur(bgr_roi, (5, 5), 1.2)
            eb = cv2.Canny(blur_roi[:, :, 0], 50, 140)
            eg = cv2.Canny(blur_roi[:, :, 1], 50, 140)
            er = cv2.Canny(blur_roi[:, :, 2], 50, 140)
            edges_roi = np.maximum(eb, np.maximum(eg, er))
            mask_inner = np.zeros((rh, rw), dtype=np.uint8)
            cv2.ellipse(
                mask_inner,
                ((cx - rx0, cy - ry0), (max(6.0, rx * 1.45), max(6.0, ry * 1.45)), math.degrees(ang_rad)),
                255,
                -1,
            )
            edges_in = cv2.bitwise_and(edges_roi, mask_inner)
            in_cnts, _ = cv2.findContours(edges_in, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            outer_area = max(50.0, math.pi * rx * ry)
            min_in_area = max(24.0, outer_area * 0.015)
            max_in_area = outer_area * 0.72
            ring_cands: list[tuple[float, float, float, float]] = []  # (area, mcx, mcy, circ)
            for ic in in_cnts:
                ia = cv2.contourArea(ic)
                if not (min_in_area <= ia <= max_in_area):
                    continue
                perim = cv2.arcLength(ic, True)
                if perim <= 1e-3:
                    continue
                circ = 4.0 * math.pi * ia / (perim * perim)
                if circ < 0.45:
                    continue
                mm = cv2.moments(ic)
                if mm["m00"] > 1e-3:
                    mcx = mm["m10"] / mm["m00"] + rx0
                    mcy = mm["m01"] / mm["m00"] + ry0
                    dx_n = (mcx - cx) * cos_a + (mcy - cy) * sin_a
                    dy_n = -(mcx - cx) * sin_a + (mcy - cy) * cos_a
                    r2 = (dx_n / max(rx, 1.0)) ** 2 + (dy_n / max(ry, 1.0)) ** 2
                    if r2 < 0.28:
                        ring_cands.append((ia, mcx, mcy, circ))

            # Pick innermost circular ring for c_in and optional mid-ring for fisheye/perspective curvature
            cx_mid, cy_mid, t_mid = cx, cy, 0.5
            inner_cands = [rc for rc in ring_cands if rc[0] <= outer_area * 0.26]
            if inner_cands:
                # Prefer high circularity + smallest area near center
                best_ic = max(inner_cands, key=lambda rc: rc[3] - 0.20 * (rc[0] / (outer_area * 0.26)))
                cx_in, cy_in = best_ic[1], best_ic[2]
                cv2.circle(vis, (int(round(cx_in)), int(round(cy_in))), 3, (255, 255, 0), 1)
            mid_cands = [rc for rc in ring_cands if outer_area * 0.20 < rc[0] <= outer_area * 0.68]
            if mid_cands:
                best_mc = max(mid_cands, key=lambda rc: rc[3])
                cx_mid, cy_mid = best_mc[1], best_mc[2]
                t_mid = max(0.25, min(0.80, math.sqrt(best_mc[0] / outer_area)))

            # 2) Vectorized Canny-Edge-Midpoint Ray Sampling on ROI
            color_vals = {"K": -2, "R": -1, "Y": 0, "G": 1, "B": 2}
            ray_seqs: list[tuple[str, ...]] = []
            n_steps = 40
            edges_dil = cv2.dilate(edges_roi, np.ones((3, 3), dtype=np.uint8))

            def _sample_hsv_code(px_f: float, py_f: float) -> str | None:
                px_r = int(round(px_f)) - rx0
                py_r = int(round(py_f)) - ry0
                if not (0 <= px_r < rw and 0 <= py_r < rh):
                    return None
                h_v, s_v, v_v = hsv_med[py_r, px_r]
                if int(v_v) < val_blk:
                    return "K"
                if int(s_v) < sat_th:
                    return None
                hv = int(h_v)
                if hv < 15 or hv >= 165:
                    return "R"
                if hv < 42:
                    return "Y"
                if hv < 92:
                    return "G"
                if hv < 145:
                    return "B"
                return "R"

            def _ray_pt(t_val: float, cx_o: float, cy_o: float, ox: float, oy: float) -> tuple[float, float]:
                if t_val <= t_mid:
                    u = t_val / max(t_mid, 1e-4)
                    ccx = cx_in + u * (cx_mid - cx_in)
                    ccy = cy_in + u * (cy_mid - cy_in)
                else:
                    u = (t_val - t_mid) / max(1.0 - t_mid, 1e-4)
                    ccx = cx_mid + u * (cx_o - cx_mid)
                    ccy = cy_mid + u * (cy_o - cy_mid)
                return ccx + ox * t_val, ccy + oy * t_val

            t_steps = np.linspace(0.86, 0.06, n_steps, dtype=np.float32)
            u_low = t_steps / max(t_mid, 1e-4)
            u_hi = (t_steps - t_mid) / max(1.0 - t_mid, 1e-4)
            is_low = t_steps <= t_mid
            ccx_steps = np.where(is_low, cx_in + u_low * (cx_mid - cx_in), cx_mid + u_hi * (cx - cx_mid))
            ccy_steps = np.where(is_low, cy_in + u_low * (cy_mid - cy_in), cy_mid + u_hi * (cy - cy_mid))

            ths = (2.0 * np.pi / num_rays) * np.arange(num_rays, dtype=np.float32)
            lx_arr = rx * np.cos(ths)
            ly_arr = ry * np.sin(ths)
            off_x_arr = lx_arr * cos_a - ly_arr * sin_a
            off_y_arr = lx_arr * sin_a + ly_arr * cos_a

            px_grid = np.rint(ccx_steps[None, :] + off_x_arr[:, None] * t_steps[None, :]).astype(np.int32) - rx0
            py_grid = np.rint(ccy_steps[None, :] + off_y_arr[:, None] * t_steps[None, :]).astype(np.int32) - ry0
            in_b = (px_grid >= 0) & (px_grid < rw) & (py_grid >= 0) & (py_grid < rh)
            edge_hits = in_b & (edges_dil[np.clip(py_grid, 0, rh - 1), np.clip(px_grid, 0, rw - 1)] > 0)

            for ri in range(num_rays):
                off_x = float(off_x_arr[ri])
                off_y = float(off_y_arr[ri])
                edge_ts: list[float] = [1.0]
                for si in np.flatnonzero(edge_hits[ri]):
                    t_cur = float(t_steps[si])
                    if edge_ts[-1] - t_cur >= 0.14:
                        edge_ts.append(t_cur)
                if edge_ts[-1] > 0.08:
                    edge_ts.append(0.0)
                else:
                    edge_ts[-1] = 0.0

                # Build midpoint sample t-values (subdividing wide intervals if adjacent rings share a color)
                sample_ts: list[float] = []
                if len(edge_ts) == 2:
                    # 0 inner Canny edges -> 1 solid ring
                    sample_ts.append(0.50)
                else:
                    dts = [edge_ts[ei] - edge_ts[ei + 1] for ei in range(len(edge_ts) - 1)]
                    is_five_ring = min(dts) < 0.30 or edge_ts[1] >= 0.72
                    for ei, dt in enumerate(dts):
                        t_hi = edge_ts[ei]
                        n_sub = max(1, int(round(dt / 0.20))) if (is_five_ring and dt >= 0.34) else 1
                        for k in range(n_sub):
                            t_mid_k = t_hi - (k + 0.5) * (dt / n_sub)
                            sample_ts.append(t_mid_k)

                seq_list: list[str] = []
                for t_s in sample_ts[:5]:
                    sx_f, sy_f = _ray_pt(t_s, cx, cy, off_x, off_y)
                    code = _sample_hsv_code(sx_f, sy_f)
                    if code is not None:
                        seq_list.append(code)
                        cv2.circle(vis, (int(round(sx_f)), int(round(sy_f))), 2, (255, 255, 255), -1)

                if seq_list:
                    ray_seqs.append(tuple(seq_list))

            if ray_seqs:
                from collections import Counter as _Counter
                ring_codes = list(_Counter(ray_seqs).most_common(1)[0][0])
            else:
                ring_codes = []

            cv2.drawMarker(vis, (int(round(cx_in)), int(round(cy_in))), (255, 255, 0), cv2.MARKER_CROSS, 10, 2)

            total = sum(color_vals.get(c, 0) for c in ring_codes)
            if not ring_codes:
                state_lbl = "? [empty]"
            elif total == 2:
                state_lbl = "HARMED (2)"
            elif total == 1:
                state_lbl = "STABLE (1)"
            elif total == 0:
                state_lbl = "UNHARMED (0)"
            else:
                state_lbl = f"SUM={total}"

            cv2.ellipse(vis, ((cx, cy), (rx * 2.0, ry * 2.0), math.degrees(ang_rad)), (60, 255, 110), 2)
            cv2.putText(vis, state_lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 120), 2, cv2.LINE_AA)
            node.last_info = f"{state_lbl} [{''.join(ring_codes)}]"
            pin_values[node.outputs[0].id] = vis
            if len(node.outputs) > 1:
                pin_values[node.outputs[1].id] = node.last_info
            return vis

        if op == "onnx_classifier":
            import json
            from pathlib import Path

            img = get_in(node, 0)
            contours_in = get_in(node, 1) if len(node.inputs) > 1 else None
            has_img = img is not None and isinstance(img, np.ndarray) and img.size > 0
            has_cnts = isinstance(contours_in, list) and len(contours_in) > 0
            if not has_img and not has_cnts:
                node.last_info = "no input"
                return None

            onnx_path_str = str(p.get("onnx_path", "models/smiley_32x32.onnx")).strip()
            conf_thresh = float(p.get("conf_thresh", 0.55))
            onnx_file = Path(onnx_path_str)
            if not onnx_file.is_file():
                vis = cv2.resize(
                    img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR),
                    (128, 128),
                    interpolation=cv2.INTER_NEAREST,
                )
                cv2.putText(vis, "NO ONNX", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255), 2, cv2.LINE_AA)
                node.last_info = "missing .onnx"
                pin_values[node.outputs[0].id] = vis
                return vis

            labels_file = onnx_file.with_suffix(".labels.json")
            lbl_mtime = labels_file.stat().st_mtime if labels_file.is_file() else 0.0
            mtime = (onnx_file.stat().st_mtime, lbl_mtime)
            cached = self._onnx_cache.get(onnx_path_str)
            if cached is None or cached[0] != mtime:
                net = cv2.dnn.readNetFromONNX(str(onnx_file))
                classes = ["happy", "sad", "neutral", "unknown"]
                in_sz = 32
                meta_prep = "gray"
                if labels_file.is_file():
                    try:
                        meta = json.loads(labels_file.read_text(encoding="utf-8"))
                        classes = list(meta.get("classes", classes))
                        in_sz = int(meta.get("input_size", in_sz))
                        meta_prep = str(meta.get("preprocess", "gray"))
                    except Exception:
                        pass
                cached = (mtime, net, classes, in_sz, meta_prep)
                self._onnx_cache[onnx_path_str] = cached

            _, net, classes, in_sz, meta_prep = cached
            prep_p = str(p.get("preprocess", "auto")).lower()
            use_otsu = (meta_prep == "otsu") if prep_p == "auto" else (prep_p == "otsu")
            max_rois = max(1, int(p.get("max_rois", 4)))

            patches: list[np.ndarray] = []
            if isinstance(contours_in, list) and len(contours_in) > 0:
                src_gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY) if src_bgr.ndim == 3 else src_bgr
                for c_r in sorted(contours_in, key=cv2.contourArea, reverse=True)[:max_rois]:
                    rx, ry, rbw, rbh = cv2.boundingRect(c_r)
                    side = max(rbw, rbh) + 8
                    cx_r, cy_r = rx + rbw * 0.5, ry + rbh * 0.5
                    sx0, sy0 = int(round(cx_r - side * 0.5)), int(round(cy_r - side * 0.5))
                    sx1, sy1 = sx0 + side, sy0 + side
                    ix0, iy0 = max(0, sx0), max(0, sy0)
                    ix1, iy1 = min(src_gray.shape[1], sx1), min(src_gray.shape[0], sy1)
                    sub = src_gray[iy0:iy1, ix0:ix1]
                    if sub.size == 0:
                        continue
                    if ix0 != sx0 or iy0 != sy0 or ix1 != sx1 or iy1 != sy1:
                        sub = cv2.copyMakeBorder(sub, iy0 - sy0, sy1 - iy1, ix0 - sx0, sx1 - ix1, cv2.BORDER_CONSTANT, value=255)
                    if int(sub.max()) - int(sub.min()) >= 8:
                        patches.append(sub)

            if not patches:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                if int(gray.max()) - int(gray.min()) >= 8:
                    patches.append(gray)

            if not patches:
                vis = np.zeros((128, 128, 3), dtype=np.uint8)
                cv2.putText(vis, "NO ROI", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 2, cv2.LINE_AA)
                node.last_info = "no ROI"
                if hasattr(node, "_vote_hist"):
                    node._vote_hist.clear()
                pin_values[node.outputs[0].id] = vis
                if len(node.outputs) > 1:
                    pin_values[node.outputs[1].id] = ""
                return vis

            prep_list: list[np.ndarray] = []
            for patch in patches:
                rz = cv2.resize(patch, (in_sz, in_sz), interpolation=cv2.INTER_AREA)
                if use_otsu:
                    _, rz = cv2.threshold(rz, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                prep_list.append(rz)

            blob = np.stack([r.astype(np.float32) * (1.0 / 255.0) for r in prep_list], axis=0)[:, None, :, :]
            net.setInput(blob)
            all_logits = net.forward().reshape(len(prep_list), -1).astype(np.float64)

            best_row = 0
            best_cls = "unknown"
            best_conf = 0.0
            best_score = -1.0
            for ri in range(len(prep_list)):
                lg = all_logits[ri] - float(np.max(all_logits[ri]))
                pr = np.exp(lg)
                pr /= float(np.sum(pr)) + 1e-12
                ci = int(np.argmax(pr))
                cf = float(pr[ci])
                cn = classes[ci] if ci < len(classes) else f"cls{ci}"
                # Prefer high-confidence non-unknown victims over background/unknown blobs
                score = cf + (1.0 if (cf >= conf_thresh and cn.lower() != "unknown") else 0.0)
                if score > best_score:
                    best_score = score
                    best_row = ri
                    best_cls = cn
                    best_conf = cf

            resized = prep_list[best_row]
            cls_name = best_cls
            accepted = best_conf >= conf_thresh

            # Optional 3-frame temporal majority vote when running live
            t_votes = max(1, int(p.get("temporal_votes", 1)))
            if t_votes > 1:
                from collections import Counter, deque
                hist = getattr(node, "_vote_hist", None)
                if hist is None or hist.maxlen != t_votes:
                    hist = deque(maxlen=t_votes)
                    setattr(node, "_vote_hist", hist)
                hist.append(cls_name if accepted else "")
                if len(hist) >= 2:
                    top_lbl, top_cnt = Counter(hist).most_common(1)[0]
                    if top_lbl and top_cnt >= 2:
                        cls_name = top_lbl
                        accepted = True

            vis = cv2.resize(
                cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR),
                (128, 128),
                interpolation=cv2.INTER_NEAREST,
            )
            col = (60, 255, 110) if accepted else (0, 180, 255)
            lbl = f"{cls_name} {best_conf * 100:.0f}%"
            cv2.putText(vis, lbl, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
            node.last_info = lbl if accepted else f"? ({lbl})"
            if accepted and cls_name.lower() != "unknown":
                self.last_detection = (cls_name.lower(), best_conf)
            pin_values[node.outputs[0].id] = vis
            if len(node.outputs) > 1:
                pin_values[node.outputs[1].id] = node.last_info
            return vis

        if op == "victim_overlay":
            img_in = get_in(node, 0)
            vis = _ensure_bgr(img_in).copy() if img_in is not None else src_bgr.copy()
            contours = get_in(node, 1)
            cnn_txt = get_in(node, 2)
            cog_txt = get_in(node, 3)

            cnn_s = str(cnn_txt).strip() if cnn_txt else ""
            cog_s = str(cog_txt).strip() if cog_txt else ""
            is_valid_cnn = bool(cnn_s) and not cnn_s.startswith("?") and "unknown" not in cnn_s.lower() and cnn_s != "no ROI"

            if contours:
                col_c = (60, 255, 110) if is_valid_cnn else (170, 170, 170)
                for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
                    if len(c) >= 5:
                        try:
                            cv2.ellipse(vis, cv2.fitEllipse(c), col_c, 2)
                            continue
                        except cv2.error:
                            pass
                    cv2.drawContours(vis, [c], -1, col_c, 2)

            if cnn_s:
                col_t = (60, 255, 110) if is_valid_cnn else (0, 180, 255)
                cv2.putText(vis, f"CNN: {cnn_s}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col_t, 2, cv2.LINE_AA)
            else:
                cv2.putText(vis, "CNN: --", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 160), 1, cv2.LINE_AA)

            if cog_s and cog_s != "gated":
                cv2.putText(vis, f"COG: {cog_s}", (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 220, 255), 2, cv2.LINE_AA)
                node.last_info = f"{cnn_s} | {cog_s}"
            else:
                node.last_info = cnn_s or "idle"

            pin_values[node.outputs[0].id] = vis
            return vis

        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [
                {
                    "id": n.id,
                    "op": n.op,
                    "title": n.title,
                    "pos": n.pos,
                    "params": n.params,
                    "bypass": n.bypass,
                    "inputs": [{"id": p.id, "name": p.name, "kind": p.kind, "pin_type": p.pin_type} for p in n.inputs],
                    "outputs": [{"id": p.id, "name": p.name, "kind": p.kind, "pin_type": p.pin_type} for p in n.outputs],
                }
                for n in self.nodes.values()
            ],
            "links": [
                {
                    "id": lk.id,
                    "src_node": lk.src_node,
                    "src_pin": lk.src_pin,
                    "dst_node": lk.dst_node,
                    "dst_pin": lk.dst_pin,
                }
                for lk in self.links.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VisionGraph:
        g = cls()
        max_nid, max_pid, max_lid = 0, 99, 9999
        for nd in data.get("nodes", []):
            ins = [PinDef(**p) for p in nd.get("inputs", [])]
            outs = [PinDef(**p) for p in nd.get("outputs", [])]
            for p in ins + outs:
                max_pid = max(max_pid, p.id)
            n = VisionNode(
                id=int(nd["id"]),
                op=nd["op"],
                title=nd.get("title", nd["op"]),
                pos=[float(nd["pos"][0]), float(nd["pos"][1])],
                params=dict(nd.get("params", {})),
                bypass=bool(nd.get("bypass", False)),
                inputs=ins,
                outputs=outs,
            )
            g.nodes[n.id] = n
            max_nid = max(max_nid, n.id)
        for lk in data.get("links", []):
            l_obj = VisionLink(
                id=int(lk["id"]),
                src_node=int(lk["src_node"]),
                src_pin=int(lk["src_pin"]),
                dst_node=int(lk["dst_node"]),
                dst_pin=int(lk["dst_pin"]),
            )
            g.links[l_obj.id] = l_obj
            max_lid = max(max_lid, l_obj.id)
        g._next_node_id = max_nid + 1
        g._next_pin_id = max_pid + 1
        g._next_link_id = max_lid + 1
        g.needs_pos_init = True
        return g


def _wire_modular_ellipse_roi(
    g: VisionGraph,
    ell: VisionNode,
    img_node: VisionNode,
    size_preset: int,
    x0: float,
    y0: float,
    binarize: bool = True,
) -> None:
    """Wire modular ellipse-mask (white outside) -> tight crop -> pad square -> resize -> CLAHE/thresh -> output."""
    step = 220
    mask_w = g.add_node("bitwise", (x0, y0))
    mask_w.params["op"] = 5  # Mask (White BG)
    crop = g.add_node("roi_crop", (x0 + step, y0))
    crop.params.update({"index": 0, "pad": 0, "square_pad": False, "fit_view": False})
    pad_sq = g.add_node("pad_square", (x0 + step * 2, y0))
    pad_sq.params["color"] = 0  # White (255)
    scale = g.add_node("resize", (x0 + step * 3, y0))
    scale.params.update({"preset": size_preset, "interp": 0})
    clahe_roi = g.add_node("clahe", (x0 + step * 4, y0))
    clahe_roi.params.update({"clip_limit": 2.2, "tile_grid": 4})

    g.add_link(img_node.outputs[0].id, mask_w.inputs[0].id)
    g.add_link(ell.outputs[2].id, mask_w.inputs[1].id)
    g.add_link(ell.outputs[1].id, crop.inputs[0].id)
    g.add_link(mask_w.outputs[0].id, crop.inputs[1].id)
    g.add_link(crop.outputs[0].id, pad_sq.inputs[0].id)
    g.add_link(pad_sq.outputs[0].id, scale.inputs[0].id)
    g.add_link(scale.outputs[0].id, clahe_roi.inputs[0].id)

    if binarize:
        ath_roi = g.add_node("adaptive_thresh", (x0 + step * 5, y0))
        ath_roi.params.update({"method": 1, "block_size": 9, "c_val": 2, "invert": False})
        out = g.add_node("output", (x0 + step * 6, y0))
        g.add_link(clahe_roi.outputs[0].id, ath_roi.inputs[0].id)
        g.add_link(ath_roi.outputs[0].id, out.inputs[0].id)
    else:
        out = g.add_node("output", (x0 + step * 5, y0))
        g.add_link(clahe_roi.outputs[0].id, out.inputs[0].id)


def build_default_smiley_graph() -> VisionGraph:
    """Create a ready-to-run modular smiley ROI detection pipeline ending in a 32x32 output."""
    g = VisionGraph()
    src = g.add_node("source", (20, 60))
    clahe = g.add_node("clahe", (230, 60))
    blur = g.add_node("blur", (440, 60))
    ath = g.add_node("adaptive_thresh", (650, 60))
    morph = g.add_node("morphology", (230, 290))
    cnts = g.add_node("find_contours", (440, 290))
    ell = g.add_node("ellipse_filter", (650, 290))

    g.add_link(src.outputs[0].id, clahe.inputs[0].id)
    g.add_link(clahe.outputs[0].id, blur.inputs[0].id)
    g.add_link(blur.outputs[0].id, ath.inputs[0].id)
    g.add_link(ath.outputs[0].id, morph.inputs[0].id)
    g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
    g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
    g.add_link(src.outputs[0].id, ell.inputs[1].id)
    _wire_modular_ellipse_roi(g, ell, clahe, size_preset=0, x0=880, y0=290, binarize=True)
    return g


VISION_PRESETS = [
    "Smiley Adaptive + Ellipse",
    "Smiley Otsu + Fill Holes",
    "Color-Invariant Contrast (LAB)",
    "Hough Circle Detector",
    "Canny Edge + Convex Hull",
    "Smiley CNN Ready (32x32 Gray)",
    "Modular ROI 64x64 (Separate Nodes)",
    "Cognitive 5-Ring Ray-Sampler",
    "Gray+HSV-Sat ROI -> CNN -> Cognitive",
]


def build_preset_graph(preset_idx: int) -> VisionGraph:
    """Build one of the 5 built-in smiley ROI detection presets."""
    if preset_idx == 1:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (230, 60))
        gray.params["mode"] = 1  # LAB L
        gam = g.add_node("gamma", (440, 60))
        clahe = g.add_node("clahe", (650, 60))
        th = g.add_node("threshold", (230, 290))
        fill = g.add_node("fill_holes", (440, 290))
        blob = g.add_node("blob_filter", (650, 290))
        cnts = g.add_node("find_contours", (860, 290))
        ell = g.add_node("ellipse_filter", (860, 60))
        out = g.add_node("output", (1090, 60))
        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, gam.inputs[0].id)
        g.add_link(gam.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, th.inputs[0].id)
        g.add_link(th.outputs[0].id, fill.inputs[0].id)
        g.add_link(fill.outputs[0].id, blob.inputs[0].id)
        g.add_link(blob.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        g.add_link(ell.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 2:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (230, 60))
        gray.params["mode"] = 4  # RGB Max-Min Contrast
        norm = g.add_node("normalize", (440, 60))
        blur = g.add_node("blur", (650, 60))
        ath = g.add_node("adaptive_thresh", (230, 290))
        morph = g.add_node("morphology", (440, 290))
        cnts = g.add_node("find_contours", (650, 290))
        sym = g.add_node("symmetry_score", (870, 290))
        out = g.add_node("output", (1100, 290))
        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, norm.inputs[0].id)
        g.add_link(norm.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, ath.inputs[0].id)
        g.add_link(ath.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, sym.inputs[0].id)
        g.add_link(src.outputs[0].id, sym.inputs[1].id)
        g.add_link(sym.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 3:
        g = VisionGraph()
        src = g.add_node("source", (30, 140))
        clahe = g.add_node("clahe", (250, 140))
        blur = g.add_node("blur", (470, 140))
        blur.params["method"] = 1  # Median
        hc = g.add_node("hough_circles", (690, 140))
        out = g.add_node("output", (920, 140))
        g.add_link(src.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, hc.inputs[0].id)
        g.add_link(hc.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 4:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        clahe = g.add_node("clahe", (230, 60))
        blur = g.add_node("blur", (440, 60))
        canny = g.add_node("canny", (650, 60))
        morph = g.add_node("morphology", (230, 290))
        cnts = g.add_node("find_contours", (440, 290))
        hull = g.add_node("convex_hull", (650, 290))
        ell = g.add_node("ellipse_filter", (870, 290))
        out = g.add_node("output", (1090, 290))
        g.add_link(src.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, canny.inputs[0].id)
        g.add_link(canny.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, hull.inputs[0].id)
        g.add_link(hull.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        g.add_link(ell.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 5:
        # Tuned High-Recall, Color-Invariant 32x32 Grayscale CNN Training Pipeline
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (220, 60))
        gray.params["mode"] = 1  # LAB L (color-invariant luminance)
        clahe = g.add_node("clahe", (420, 60))
        clahe.params.update({"clip_limit": 2.8, "tile_grid": 8})
        blur = g.add_node("blur", (620, 60))
        blur.params.update({"method": 0, "ksize": 3, "sigma": 0.9})
        ath = g.add_node("adaptive_thresh", (830, 60))
        ath.params.update({"method": 1, "block_size": 23, "c_val": 5, "invert": True})
        morph = g.add_node("morphology", (220, 300))
        morph.params.update({"op": 1, "shape": 1, "ksize": 3, "iterations": 1})
        cnts = g.add_node("find_contours", (420, 300))
        cnts.params.update({"mode": 1, "min_area": 120, "max_area": 65000})  # Tree
        ell = g.add_node("ellipse_filter", (630, 300))
        ell.params.update({
            "min_area": 150,
            "max_area": 55000,
            "min_aspect": 0.45,
            "max_aspect": 2.10,
            "min_circularity": 0.35,
            "min_solidity": 0.55,
        })
        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, ath.inputs[0].id)
        g.add_link(ath.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        _wire_modular_ellipse_roi(g, ell, clahe, size_preset=0, x0=860, y0=300, binarize=False)
        return g

    if preset_idx == 6:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (210, 60))
        gray.params["mode"] = 1  # LAB L
        clahe1 = g.add_node("clahe", (400, 60))
        clahe1.params.update({"clip_limit": 2.4, "tile_grid": 8})
        blur = g.add_node("blur", (590, 60))
        blur.params.update({"method": 0, "ksize": 3, "sigma": 0.9})
        ath1 = g.add_node("adaptive_thresh", (780, 60))
        ath1.params.update({"method": 1, "block_size": 23, "c_val": 5, "invert": True})
        morph = g.add_node("morphology", (210, 300))
        morph.params.update({"op": 1, "shape": 1, "ksize": 3, "iterations": 1})
        cnts = g.add_node("find_contours", (400, 300))
        cnts.params.update({"mode": 1, "min_area": 120, "max_area": 65000})
        ell = g.add_node("ellipse_filter", (590, 300))
        ell.params.update({
            "min_area": 150,
            "max_area": 55000,
            "min_aspect": 0.45,
            "max_aspect": 2.10,
            "min_circularity": 0.35,
            "min_solidity": 0.55,
        })

        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, clahe1.inputs[0].id)
        g.add_link(clahe1.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, ath1.inputs[0].id)
        g.add_link(ath1.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        _wire_modular_ellipse_roi(g, ell, gray, size_preset=1, x0=780, y0=300, binarize=True)
        return g

    if preset_idx == 7:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (220, 60))
        gray.params["mode"] = 1  # LAB L
        clahe = g.add_node("clahe", (420, 60))
        clahe.params.update({"clip_limit": 2.4, "tile_grid": 8})
        ath = g.add_node("adaptive_thresh", (620, 60))
        ath.params.update({"method": 1, "block_size": 25, "c_val": 5, "invert": True})
        morph = g.add_node("morphology", (220, 300))
        morph.params.update({"op": 1, "shape": 1, "ksize": 3, "iterations": 1})
        cnts = g.add_node("find_contours", (420, 300))
        cnts.params.update({"mode": 0, "min_area": 180, "max_area": 70000})
        ell = g.add_node("ellipse_filter", (620, 300))
        ell.params.update({"min_area": 200, "max_area": 65000, "min_aspect": 0.45, "max_aspect": 2.10, "min_circularity": 0.40, "min_solidity": 0.60})
        cog = g.add_node("cognitive_rings", (860, 300))
        cog.params.update({"num_rays": 16, "sat_thresh": 55, "val_black": 65, "index": 0})
        out = g.add_node("output", (1090, 300))

        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, ath.inputs[0].id)
        g.add_link(ath.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        g.add_link(src.outputs[0].id, cog.inputs[0].id)
        g.add_link(ell.outputs[1].id, cog.inputs[1].id)
        g.add_link(cog.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 8:
        # Non-white / Contrast Whole-Circle ROI -> 5-Class ONNX CNN -> Gated Cognitive Ray-Sampler
        g = VisionGraph()
        src = g.add_node("source", (20, 180))

        # Branch A: Non-white dark / low-brightness shapes (LAB L < 185)
        gray = g.add_node("grayscale", (220, 40))
        gray.params["mode"] = 1  # LAB L
        th_l = g.add_node("threshold", (420, 40))
        th_l.params.update({"mode": 1, "thresh": 185})  # THRESH_BINARY_INV

        # Branch B: Any non-white color (BGR -> HSV -> Channel Split(S) -> Threshold > 42)
        to_hsv = g.add_node("color_convert", (220, 240))
        to_hsv.params["space"] = 0  # BGR2HSV
        hsv_s = g.add_node("channel_split", (420, 240))
        hsv_s.params["channel"] = 1  # HSV Saturation
        th_s = g.add_node("threshold", (620, 240))
        th_s.params.update({"mode": 0, "thresh": 42})  # THRESH_BINARY

        # Combine -> Fill Holes -> Close -> Whole-Circle Contours
        lor = g.add_node("bitwise", (840, 130))
        lor.params["op"] = 2  # OR
        fill = g.add_node("fill_holes", (1020, 130))
        morph = g.add_node("morphology", (1200, 130))
        morph.params.update({"op": 1, "shape": 1, "ksize": 3, "iterations": 1})
        cnts = g.add_node("find_contours", (1380, 130))
        cnts.params.update({"mode": 0, "min_area": 140, "max_area": 70000})
        ell = g.add_node("ellipse_filter", (1580, 130))
        ell.params.update({
            "min_area": 160,
            "max_area": 65000,
            "min_aspect": 0.45,
            "min_circ": 0.42,
            "min_inner_contrast": 0.0,
        })

        # 32x32 Grayscale ROI -> 5-Class ONNX CNN (happy/sad/neutral/cognitive/unknown)
        roi = g.add_node("roi_crop", (1380, 340))
        roi.params.update({"size": 32, "pad": 4, "index": 0})
        clf = g.add_node("onnx_classifier", (1580, 340))
        clf.params.update({"onnx_path": "models/smiley_32x32.onnx", "conf_thresh": 0.55})

        # Gated Cognitive Ray-Sampler (triggers when CNN Label == 'cognitive') + Victim Overlay Endnode
        cog = g.add_node("cognitive_rings", (1800, 260))
        cog.params.update({"num_rays": 16, "sat_thresh": 45, "val_black": 65, "index": 0, "only_when_cognitive": True})
        ovl = g.add_node("victim_overlay", (2040, 160))
        out = g.add_node("output", (2260, 160))

        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, th_l.inputs[0].id)
        g.add_link(src.outputs[0].id, to_hsv.inputs[0].id)
        g.add_link(to_hsv.outputs[0].id, hsv_s.inputs[0].id)
        g.add_link(hsv_s.outputs[0].id, th_s.inputs[0].id)
        g.add_link(th_l.outputs[0].id, lor.inputs[0].id)
        g.add_link(th_s.outputs[0].id, lor.inputs[1].id)
        g.add_link(lor.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, fill.inputs[0].id)
        g.add_link(fill.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        g.add_link(ell.outputs[1].id, roi.inputs[0].id)
        g.add_link(src.outputs[0].id, roi.inputs[1].id)
        g.add_link(roi.outputs[0].id, clf.inputs[0].id)
        g.add_link(ell.outputs[1].id, clf.inputs[1].id)
        g.add_link(src.outputs[0].id, cog.inputs[0].id)
        g.add_link(ell.outputs[1].id, cog.inputs[1].id)
        g.add_link(clf.outputs[1].id, cog.inputs[2].id)
        g.add_link(src.outputs[0].id, ovl.inputs[0].id)
        g.add_link(ell.outputs[1].id, ovl.inputs[1].id)
        g.add_link(clf.outputs[1].id, ovl.inputs[2].id)
        g.add_link(cog.outputs[1].id, ovl.inputs[3].id)
        g.add_link(ovl.outputs[0].id, out.inputs[0].id)
        return g

    return build_default_smiley_graph()


def save_vision_graph(graph: VisionGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")


def load_vision_graph(path: Path) -> VisionGraph:
    return VisionGraph.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _ensure_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def apply_sensor_noise(
    bgr: np.ndarray,
    grain_sigma: float = 0.0,
    jpeg_quality: int = 100,
    motion_blur_k: int = 0,
    vignette_strength: float = 0.0,
    chromatic_shift_px: float = 0.0,
) -> np.ndarray:
    """Apply optional motion blur, chromatic aberration, vignette, Gaussian grain, and JPEG artifacts."""
    out = bgr
    if motion_blur_k >= 3:
        k = int(motion_blur_k) | 1
        ang = float(np.random.uniform(0.0, 180.0))
        ker = np.zeros((k, k), dtype=np.float32)
        ker[k // 2, :] = 1.0
        rot_m = cv2.getRotationMatrix2D((k * 0.5 - 0.5, k * 0.5 - 0.5), ang, 1.0)
        ker = cv2.warpAffine(ker, rot_m, (k, k))
        s = float(ker.sum())
        if s > 1e-6:
            ker /= s
            out = cv2.filter2D(out, -1, ker)

    if chromatic_shift_px > 0.1 and out.ndim == 3 and out.shape[2] == 3:
        h, w = out.shape[:2]
        dx = int(round(chromatic_shift_px))
        if dx >= 1:
            b, g, r = cv2.split(out)
            r_shift = np.roll(r, dx, axis=1)
            b_shift = np.roll(b, -dx, axis=1)
            out = cv2.merge([b_shift, g, r_shift])

    if vignette_strength > 0.01:
        h, w = out.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        nx = (xx - w * 0.5) / max(w * 0.5, 1.0)
        ny = (yy - h * 0.5) / max(h * 0.5, 1.0)
        r2 = nx * nx + ny * ny
        vig = np.clip(1.0 - vignette_strength * r2 * 0.65, 0.25, 1.0).astype(np.float32)
        if out.ndim == 3:
            vig = vig[:, :, None]
        out = np.clip(out.astype(np.float32) * vig, 0, 255).astype(np.uint8)

    if grain_sigma > 0.05:
        noise = np.random.normal(0.0, grain_sigma, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if 1 <= jpeg_quality < 99:
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


def read_gl_texture_bgr(tex: moderngl.Texture) -> np.ndarray:
    """Read a ModernGL RGBA texture into a top-down BGR uint8 numpy array."""
    w, h = tex.size
    raw = np.frombuffer(tex.read(), dtype=np.uint8).reshape((h, w, 4))
    return cv2.cvtColor(raw[::-1], cv2.COLOR_RGBA2BGR)


def upload_bgr_to_gl_texture(
    ctx: moderngl.Context,
    tex: moderngl.Texture | None,
    bgr: np.ndarray,
) -> moderngl.Texture:
    """Upload a top-down BGR/Gray uint8 array into a reusable RGBA ModernGL texture."""
    img_bgr = _ensure_bgr(bgr)
    h, w = img_bgr.shape[:2]
    rgba = np.ascontiguousarray(cv2.cvtColor(img_bgr[::-1], cv2.COLOR_BGR2RGBA))
    filt = (moderngl.NEAREST, moderngl.NEAREST) if (w <= 64 and h <= 64) else (moderngl.LINEAR, moderngl.LINEAR)
    if tex is None or tex.size != (w, h):
        if tex is not None:
            tex.release()
        tex = ctx.texture((w, h), 4, rgba)
        tex.filter = filt
    else:
        tex.filter = filt
        tex.write(rgba)
    return tex
