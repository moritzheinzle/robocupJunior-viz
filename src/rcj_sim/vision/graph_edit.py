"""GL-free graph editing helpers shared by the web API: structural validation of a whole graph document, spec-checked
parameter patches, and the display view of params that a legacy key overrides.

Design rules (docs/WEB_MIGRATION_PLAN.md chunk E1):

* Loading never validates values. Saved pipelines and built-in presets carry params that are not in ``params_spec``
  (``min_circ``, ``min_inner_contrast`` on ``ellipse_filter``) and legacy values may be out of range; they round-trip
  unchanged so evaluation and the generated C++ stay identical.
* An edit is validated against the spec (type, range, enum, odd). ``validate_graph_dict`` checks only the values that
  differ from the graph being replaced (or from the node defaults for new nodes), so a graph that was loaded with a
  legacy out-of-range value can be saved back untouched.
* ``SHADOWED_PARAMS``: ``ellipse_filter`` evaluates ``min_circ`` before ``min_circularity``. The web inspector only
  shows ``min_circularity``, so a patch to it drops the stale ``min_circ`` (otherwise the edit would have no effect),
  and :func:`effective_params` shows the value that is really in force for graphs that were not edited.
"""

from __future__ import annotations

import math
from typing import Any

from .graph import VisionGraph
from .registry import NODE_REGISTRY, VisionNode

# op -> {visible param: legacy params that take precedence over it in eval and C++ emit}
SHADOWED_PARAMS: dict[str, dict[str, tuple[str, ...]]] = {
    "ellipse_filter": {"min_circularity": ("min_circ",)},
}


class GraphError(ValueError):
    """A graph document or edit is invalid; ``errors`` lists every problem found."""

    def __init__(self, errors: list[str] | str) -> None:
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__("; ".join(self.errors))


class ParamError(GraphError):
    pass


def _is_num(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    return isinstance(v, int) or (isinstance(v, float) and math.isfinite(v))  # no isfinite(int): huge ints overflow


def _same_value(a: Any, b: Any) -> bool:
    """Equal as JSON sees it: browsers send ``1.0`` back as ``1``, but a bool is never a number."""
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def coerce_param(spec: dict[str, Any], value: Any) -> Any:
    """Validate ``value`` against one ``params_spec`` entry and return it in its canonical type."""
    t = spec.get("type")
    if t == "bool":
        if not isinstance(value, bool):
            raise ParamError(f"expected a boolean, got {value!r}")
        return value
    if t in ("int", "float"):
        if not _is_num(value):
            raise ParamError(f"expected a number, got {value!r}")
        if t == "int":
            if isinstance(value, float):
                if not value.is_integer():
                    raise ParamError(f"expected an integer, got {value!r}")
                value = int(value)
            if spec.get("odd") and value % 2 == 0:
                raise ParamError(f"{value} must be odd")
        else:
            value = float(value)
        if not spec["min"] <= value <= spec["max"]:
            raise ParamError(f"{value} is outside [{spec['min']}, {spec['max']}]")
        return value
    if t == "enum":
        for o in spec.get("options", []):
            if o["value"] == value and type(o["value"]) is type(value):
                return o["value"]
        raise ParamError(f"{value!r} is not one of {[o['value'] for o in spec.get('options', [])]}")
    if t == "str":
        if not isinstance(value, str):
            raise ParamError(f"expected a string, got {value!r}")
        return value
    raise ParamError(f"unsupported param type {t!r}")


def effective_params(node: VisionNode) -> dict[str, Any]:
    """Display overrides: for each visible param that a legacy key shadows, the value actually in force.

    Empty for nodes that are not affected, so the response only carries what the inspector must show differently
    from ``node.params``."""
    out: dict[str, Any] = {}
    for visible, legacy in SHADOWED_PARAMS.get(node.op, {}).items():
        for key in legacy:
            if key in node.params:
                out[visible] = node.params[key]
                break
    return out


def plan_param_patch(graph: VisionGraph, node_id: int, key: str, value: Any) -> tuple[VisionNode, Any, list[str]]:
    """Validate a patch without changing anything: ``(node, canonical value, stale legacy keys to drop)``."""
    node = graph.nodes.get(node_id)
    if node is None:
        raise GraphError(f"no node {node_id}")
    spec = NODE_REGISTRY.get(node.op)
    pspec = spec.params_spec.get(key) if spec is not None else None
    if pspec is None:
        raise ParamError(f"{node.op}.{key} is not an editable parameter")
    try:
        canon = coerce_param(pspec, value)
    except ParamError as exc:
        raise ParamError(f"{node.op}.{key}: {exc.errors[0]}") from None
    drop = [k for k in SHADOWED_PARAMS.get(node.op, {}).get(key, ()) if k in node.params]
    return node, canon, drop


def apply_param_patch(graph: VisionGraph, node_id: int, key: str, value: Any) -> dict[str, Any]:
    """Set one spec'd param (dropping the legacy keys that would override it) and mark the graph dirty."""
    node, canon, drop = plan_param_patch(graph, node_id, key, value)
    for k in drop:
        del node.params[k]
    node.params[key] = canon
    graph.mark_dirty()
    return {"node": node_id, "key": key, "value": canon, "dropped": drop}


# -- whole-graph documents ----------------------------------------------------------------------------------------


def _check_structure(data: Any, errs: list[str]) -> bool:
    if not isinstance(data, dict) or not isinstance(data.get("nodes"), list) or not isinstance(data.get("links", []), list):
        errs.append("graph must be an object with 'nodes' and 'links' lists")
        return False
    pin_owner: dict[int, tuple[int, str]] = {}  # pin id -> (node id, kind)
    node_ids: set[int] = set()
    for i, nd in enumerate(data["nodes"]):
        where = f"nodes[{i}]"
        if not isinstance(nd, dict) or type(nd.get("id")) is not int or not isinstance(nd.get("op"), str):
            errs.append(f"{where}: needs an integer 'id' and a string 'op'")
            continue
        nid = nd["id"]
        where = f"node {nid}"
        if nid in node_ids:
            errs.append(f"{where}: duplicate node id")
        node_ids.add(nid)
        pos = nd.get("pos")
        if not (isinstance(pos, list) and len(pos) == 2 and all(_is_num(c) for c in pos)):
            errs.append(f"{where}: 'pos' must be [x, y]")
        if not isinstance(nd.get("params", {}), dict):
            errs.append(f"{where}: 'params' must be an object")
        for group, kind in (("inputs", "in"), ("outputs", "out")):
            pins = nd.get(group, [])
            if not isinstance(pins, list):
                errs.append(f"{where}: '{group}' must be a list")
                continue
            for p in pins:
                if not isinstance(p, dict) or type(p.get("id")) is not int or not isinstance(p.get("name"), str):
                    errs.append(f"{where}: malformed pin {p!r}")
                    continue
                if p.get("kind") != kind or not isinstance(p.get("pin_type"), str):
                    errs.append(f"{where}: pin {p['id']} must have kind '{kind}' and a 'pin_type'")
                if p["id"] in pin_owner:
                    errs.append(f"{where}: duplicate pin id {p['id']}")
                pin_owner[p["id"]] = (nid, kind)
    link_ids: set[int] = set()
    dst_seen: set[int] = set()
    edges: dict[int, list[int]] = {}
    for i, lk in enumerate(data.get("links", [])):
        where = f"links[{i}]"
        if not isinstance(lk, dict) or any(type(lk.get(k)) is not int for k in ("id", "src_node", "src_pin", "dst_node", "dst_pin")):
            errs.append(f"{where}: needs integer id, src_node, src_pin, dst_node, dst_pin")
            continue
        if lk["id"] in link_ids:
            errs.append(f"{where}: duplicate link id {lk['id']}")
        link_ids.add(lk["id"])
        ok = True
        if pin_owner.get(lk["src_pin"]) != (lk["src_node"], "out"):
            errs.append(f"{where}: src_pin {lk['src_pin']} is not an output of node {lk['src_node']}")
            ok = False
        if pin_owner.get(lk["dst_pin"]) != (lk["dst_node"], "in"):
            errs.append(f"{where}: dst_pin {lk['dst_pin']} is not an input of node {lk['dst_node']}")
            ok = False
        if lk["src_node"] == lk["dst_node"]:
            errs.append(f"{where}: link from node {lk['src_node']} to itself")
            ok = False
        if lk["dst_pin"] in dst_seen:
            errs.append(f"{where}: input pin {lk['dst_pin']} already has a link")
        dst_seen.add(lk["dst_pin"])
        if ok:
            edges.setdefault(lk["src_node"], []).append(lk["dst_node"])
    if not errs and _has_cycle(node_ids, edges):
        errs.append("graph contains a cycle")
    return not errs


def _has_cycle(nodes: set[int], edges: dict[int, list[int]]) -> bool:
    indeg = {n: 0 for n in nodes}
    for dsts in edges.values():
        for d in dsts:
            indeg[d] += 1
    stack = [n for n, d in indeg.items() if d == 0]
    seen = 0
    while stack:
        n = stack.pop()
        seen += 1
        for d in edges.get(n, ()):
            indeg[d] -= 1
            if indeg[d] == 0:
                stack.append(d)
    return seen != len(nodes)


def validate_graph_dict(data: Any, previous: VisionGraph | None = None, *, check_params: bool = True) -> VisionGraph:
    """Parse a graph document, raising :class:`GraphError` listing every problem.

    Always checked: structure (ids, pins, links, one link per input) and acyclicity. With ``check_params`` also: the op
    is registered and every spec'd param whose value differs from ``previous`` (new nodes: from the node defaults) is
    valid. Params without a spec are never rejected. ``check_params=False`` is the lenient load of saved files."""
    errs: list[str] = []
    if not _check_structure(data, errs):
        raise GraphError(errs)
    if check_params:
        prev_nodes = previous.nodes if previous is not None else {}
        for nd in data["nodes"]:
            spec = NODE_REGISTRY.get(nd["op"])
            if spec is None:
                errs.append(f"node {nd['id']}: unknown op {nd['op']!r}")
                continue
            old = prev_nodes.get(nd["id"])
            same_node = old is not None and old.op == nd["op"]
            baseline = old.params if same_node else spec.default_params
            params = nd.get("params", {})
            stale: set[str] = set()
            for key, value in list(params.items()):
                if key in baseline and _same_value(baseline[key], value):
                    params[key] = baseline[key]  # keeps the stored type, so eval and C++ output stay identical
                    continue
                pspec = spec.params_spec.get(key)
                if pspec is None:
                    continue
                try:
                    params[key] = coerce_param(pspec, value)
                except ParamError as exc:
                    errs.append(f"node {nd['id']} ({nd['op']}).{key}: {exc.errors[0]}")
                    continue
                if same_node:  # an edited visible param must not stay overridden by an unchanged legacy key
                    stale.update(k for k in SHADOWED_PARAMS.get(nd["op"], {}).get(key, ())
                                 if k in params and k in baseline and _same_value(baseline[k], params[k]))
            for key in stale:
                del params[key]
        if errs:
            raise GraphError(errs)
    try:
        return VisionGraph.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:  # pragma: no cover - structure was validated above
        raise GraphError(f"invalid graph: {exc}") from None
