"""VisionGraph execution engine with cached topological order, OpenCV object caches, and lazy previews."""

from __future__ import annotations

import heapq
import json
from collections import OrderedDict
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .nodes import NODE_CATALOG_MAP, NODE_REGISTRY
from .graph_geometry import box_to_source
from .registry import EvalContext, PinDef, VisionLink, VisionNode, ensure_bgr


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
        self._undistort_cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, Any]] = OrderedDict()
        self.last_undistort: dict[int, Any] = {}  # node id -> UndistortTransform of the latest evaluate()
        self._onnx_cache: dict[str, tuple[float, tuple[float, float], Any, list[str], int, str]] = {}
        self._clahe_cache: dict[tuple[float, int], Any] = {}
        self._gamma_lut_cache: dict[tuple[float, float], np.ndarray] = {}
        self._kernel_cache: dict[tuple[int, int], np.ndarray] = {}
        self._topo_cache_key: tuple[int, int, int] | None = None
        self._topo_cache: list[int] = []
        self._in_map_cache: dict[int, int] = {}
        self.last_total_ms: float = 0.0
        self.needs_pos_init: bool = True
        self.graph_version: int = 1
        self._last_eval_key: tuple[int, int] | None = None
        self._last_eval_opts: tuple[bool, int | None, bool] | None = None
        self._last_output_bgr: np.ndarray | None = None
        self.last_detection: tuple[str, float] | None = None
        # Debug hook (eval debug view): when set, ``evaluate`` keeps its pin values in ``last_pin_values``.
        self.keep_pin_values: bool = False
        self.last_pin_values: dict[int, Any] | None = None

    def mark_dirty(self) -> None:
        self.graph_version += 1
        self._last_eval_key = None
        self._topo_cache_key = None

    def clear_onnx_cache(self) -> None:
        """Force ONNX models to reload on the next evaluation."""
        self._onnx_cache.clear()

    def get_clahe(self, clip_limit: float, tile_grid: int) -> Any:
        key = (round(clip_limit, 4), int(tile_grid))
        clahe = self._clahe_cache.get(key)
        if clahe is None:
            clahe = cv2.createCLAHE(clipLimit=key[0], tileGridSize=(key[1], key[1]))
            self._clahe_cache[key] = clahe
        return clahe

    def get_gamma_lut(self, gamma: float, gain: float) -> np.ndarray:
        key = (round(gamma, 4), round(gain, 4))
        lut = self._gamma_lut_cache.get(key)
        if lut is None:
            lut = np.clip(
                ((np.arange(256, dtype=np.float32) / 255.0) ** (1.0 / key[0])) * 255.0 * key[1],
                0,
                255,
            ).astype(np.uint8)
            self._gamma_lut_cache[key] = lut
        return lut

    def get_structuring_element(self, shape: int, ksize: int) -> np.ndarray:
        key = (int(shape), int(ksize))
        ker = self._kernel_cache.get(key)
        if ker is None:
            ker = cv2.getStructuringElement(key[0], (key[1], key[1]))
            self._kernel_cache[key] = ker
        return ker

    def add_node(self, op: str, pos: tuple[float, float] = (0.0, 0.0)) -> VisionNode:
        spec = NODE_REGISTRY.get(op)
        if spec is not None:
            title = spec.label
            in_specs = spec.inputs
            out_specs = spec.outputs
            default_params = spec.default_params
        else:
            _, _, title, in_specs, out_specs, default_params = NODE_CATALOG_MAP[op]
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

    def _ensure_topo_cache(self) -> tuple[list[int], dict[int, int]]:
        cache_key = (self.graph_version, len(self.nodes), len(self.links))
        if self._topo_cache_key == cache_key:
            return self._topo_cache, self._in_map_cache

        adj: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        indeg: dict[int, int] = {nid: 0 for nid in self.nodes}
        in_map: dict[int, int] = {}
        for lk in self.links.values():
            in_map[lk.dst_pin] = lk.src_pin
            if lk.src_node in self.nodes and lk.dst_node in self.nodes:
                adj[lk.src_node].append(lk.dst_node)
                indeg[lk.dst_node] += 1

        heap: list[tuple[int, int]] = [
            (1 if self.nodes[nid].op in ("cognitive_rings", "output") else 0, nid)
            for nid, d in indeg.items()
            if d == 0
        ]
        heapq.heapify(heap)
        order: list[int] = []
        while heap:
            _, u = heapq.heappop(heap)
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    prio = 1 if self.nodes[v].op in ("cognitive_rings", "output") else 0
                    heapq.heappush(heap, (prio, v))

        self._topo_cache = order
        self._in_map_cache = in_map
        self._topo_cache_key = cache_key
        return order, in_map

    def _topo_order(self) -> list[int]:
        order, _ = self._ensure_topo_cache()
        return order

    def evaluate(
        self,
        src_bgr: np.ndarray,
        *,
        collect_previews: bool = True,
        inspect_node_id: int | None = None,
        collect_roi_crops: bool = True,
    ) -> np.ndarray:
        """Evaluate the graph on src_bgr (H,W,3 uint8) and return output BGR image."""
        if src_bgr is None or not isinstance(src_bgr, np.ndarray) or src_bgr.size == 0:
            return np.zeros((64, 64, 3), dtype=np.uint8)
        t0_all = time.perf_counter()
        pin_values: dict[int, Any] = {}
        self.node_previews.clear()
        self.last_roi_count = 0
        self.last_rois.clear()
        self.last_undistort.clear()
        self.last_detection = None
        self.last_pin_values = pin_values if self.keep_pin_values else None

        topo_order, in_map = self._ensure_topo_cache()
        ctx = EvalContext(
            graph=self,
            src_bgr=src_bgr,
            pin_values=pin_values,
            in_map=in_map,
            collect_roi_crops=collect_roi_crops,
        )

        output_img: np.ndarray | None = None
        last_preview: np.ndarray | None = None
        for nid in topo_order:
            node = self.nodes[nid]
            t0 = time.perf_counter()
            preview: np.ndarray | None = None
            node.last_info = ""
            try:
                if node.bypass and node.inputs and node.outputs:
                    passthru = ctx.get_in(node, 0)
                    if passthru is not None:
                        ctx.set_out(node, 0, passthru)
                        if isinstance(passthru, np.ndarray):
                            preview = passthru
                        node.last_info = "BYPASS"
                else:
                    spec = NODE_REGISTRY.get(node.op)
                    if spec is not None:
                        preview = spec.eval_fn(node, ctx)
                if node.op == "output" and preview is not None:
                    output_img = preview
            except Exception as exc:
                node.last_info = f"Err: {str(exc)[:28]}"
            node.last_ms = (time.perf_counter() - t0) * 1000.0
            if preview is not None:
                last_preview = preview
                if collect_previews or nid == inspect_node_id:
                    self.node_previews[nid] = ensure_bgr(preview)

        self._add_source_boxes(src_bgr.shape[1], src_bgr.shape[0], topo_order)
        if output_img is None:
            output_img = last_preview if last_preview is not None else src_bgr
        self.last_total_ms = (time.perf_counter() - t0_all) * 1000.0
        out_bgr = ensure_bgr(output_img)
        self._last_output_bgr = out_bgr
        return out_bgr

    def _source_transforms(self, topo_order: list[int]) -> list[Any]:
        """Undistort transforms between the raw frame and the ``find_contours`` input (latest evaluate)."""
        if not self.last_undistort:
            return []
        upstream: set[int] = set()
        stack = [nid for nid, n in self.nodes.items() if n.op == "find_contours"]
        while stack:
            nid = stack.pop()
            for lk in self.links.values():
                if lk.dst_node == nid and lk.src_node not in upstream:
                    upstream.add(lk.src_node)
                    stack.append(lk.src_node)
        return [self.last_undistort[n] for n in reversed(topo_order) if n in upstream and n in self.last_undistort]

    def source_box(self, bbox: Any, width: int, height: int) -> tuple[int, int, int, int]:
        """Map a pipeline-space box (as produced by ``find_contours``) to raw-frame pixels (latest evaluate)."""
        transforms = self._source_transforms(self._topo_order())
        return box_to_source(bbox, transforms, width, height) if transforms else tuple(bbox)

    def _add_source_boxes(self, width: int, height: int, topo_order: list[int]) -> None:
        """Give each ROI a ``src_bbox`` in raw-frame pixels; ``bbox`` stays in the pipeline image's pixels."""
        if not self.last_rois:
            return
        transforms = self._source_transforms(topo_order)
        for roi in self.last_rois:
            bbox = roi.get("bbox")
            if bbox is not None:
                roi["src_bbox"] = box_to_source(bbox, transforms, width, height) if transforms else tuple(bbox)

    def is_cache_valid(self, frame_key: int) -> bool:
        return self._last_eval_key == (frame_key, self.graph_version) and self._last_output_bgr is not None

    def evaluate_cached(
        self,
        src_bgr: np.ndarray,
        frame_key: int,
        *,
        collect_previews: bool = True,
        inspect_node_id: int | None = None,
        collect_roi_crops: bool = True,
    ) -> tuple[np.ndarray, bool]:
        """Evaluate only if frame_key, graph_version, or collection options changed."""
        opts = (collect_previews, inspect_node_id, collect_roi_crops)
        if self.is_cache_valid(frame_key) and self._last_eval_opts == opts and self._last_output_bgr is not None:
            return self._last_output_bgr, False
        out = self.evaluate(
            src_bgr,
            collect_previews=collect_previews,
            inspect_node_id=inspect_node_id,
            collect_roi_crops=collect_roi_crops,
        )
        self._last_eval_key = (frame_key, self.graph_version)
        self._last_eval_opts = opts
        return out, True

    def _eval_node(
        self,
        node: VisionNode,
        src_bgr: np.ndarray,
        get_in: Any,
        pin_values: dict[int, Any],
    ) -> np.ndarray | None:
        """Legacy single-node evaluation hook delegating to NODE_REGISTRY."""
        spec = NODE_REGISTRY.get(node.op)
        if spec is None:
            return None
        _, in_map = self._ensure_topo_cache()
        ctx = EvalContext(graph=self, src_bgr=src_bgr, pin_values=pin_values, in_map=in_map)
        return spec.eval_fn(node, ctx)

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


def save_vision_graph(graph: VisionGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")


def load_vision_graph(path: Path) -> VisionGraph:
    return VisionGraph.from_dict(json.loads(path.read_text(encoding="utf-8")))
