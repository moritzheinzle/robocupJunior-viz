/**
 * Pure model of the Vision node editor: the server's graph document (`VisionGraph.to_dict()`, integer node, pin and
 * link ids), its mapping to React Flow nodes/edges (string ids) and the immutable edits the editor applies.
 *
 * Rules that the tests pin down:
 * - The graph document is the source of truth. Nothing here drops or rewrites a param, a pin or an id; unknown
 *   keys (params without a spec such as `min_circ`, extra node fields) survive every edit and the flow round trip.
 * - Edits are immutable and only replace the objects they touch, so React Flow nodes keep their identity (and do not
 *   re-render) while another node is dragged.
 */
import type { components } from '../../api/schema'

export type NodeInfo = components['schemas']['NodeInfo']
export type ParamSpec = components['schemas']['ParamSpecDto']
export type TabDetail = components['schemas']['TabDetail']
export type TabSummary = components['schemas']['TabSummary']
export type SourceInfo = components['schemas']['SourceInfo']
export type VisionFrameMeta = components['schemas']['VisionFrameMeta']

export interface GPin {
  id: number
  name: string
  kind: 'in' | 'out'
  pin_type: string
  [k: string]: unknown
}

export interface GNode {
  id: number
  op: string
  title?: string
  pos: [number, number]
  params: Record<string, unknown>
  bypass?: boolean
  inputs: GPin[]
  outputs: GPin[]
  [k: string]: unknown
}

export interface GLink {
  id: number
  src_node: number
  src_pin: number
  dst_node: number
  dst_pin: number
  [k: string]: unknown
}

export interface Graph {
  nodes: GNode[]
  links: GLink[]
  [k: string]: unknown
}

export const EMPTY_GRAPH: Graph = { nodes: [], links: [] }

/** `TabDetail.graph` is typed as a free object; this is the one place that narrows it. */
export function asGraph(raw: unknown): Graph {
  const g = (raw ?? {}) as Partial<Graph>
  return { ...g, nodes: Array.isArray(g.nodes) ? g.nodes : [], links: Array.isArray(g.links) ? g.links : [] }
}

// -- React Flow mapping ------------------------------------------------------------------------------------------

export const NODE_TYPE = 'vision'

/** Data of one React Flow node: the whole graph node, so nothing about it can be lost in the flow representation. */
export interface FlowNodeData extends Record<string, unknown> {
  gn: GNode
}

export interface FlowNode {
  id: string
  type: typeof NODE_TYPE
  position: { x: number; y: number }
  data: FlowNodeData
  selected?: boolean
  measured?: { width: number; height: number }
}

export interface FlowEdge {
  id: string
  source: string
  sourceHandle: string
  target: string
  targetHandle: string
  /** Pin type of the source pin (drives the line style); not needed to rebuild the link. */
  className: string
  data: { pin_type: string }
  selected?: boolean
}

export const nodeFlowId = (id: number): string => `n${id}`
export const linkFlowId = (id: number): string => `l${id}`
export const handleId = (kind: 'in' | 'out', pin: number): string => `${kind}:${pin}`

function parseId(prefix: string, s: string): number {
  const m = new RegExp(`^${prefix}(\\d+)$`).exec(s)
  if (!m) throw new Error(`bad flow id ${JSON.stringify(s)}`)
  return Number(m[1])
}

export const parseNodeFlowId = (s: string): number => parseId('n', s)
export const parseLinkFlowId = (s: string): number => parseId('l', s)

export function parseHandle(s: string | null | undefined, kind: 'in' | 'out'): number {
  const m = new RegExp(`^${kind}:(\\d+)$`).exec(s ?? '')
  if (!m) throw new Error(`bad ${kind} handle ${JSON.stringify(s)}`)
  return Number(m[1])
}

export function pinType(g: Graph, nodeId: number, pinId: number): string {
  const n = g.nodes.find((x) => x.id === nodeId)
  return [...(n?.inputs ?? []), ...(n?.outputs ?? [])].find((p) => p.id === pinId)?.pin_type ?? 'image'
}

export interface NodeDeco {
  selected?: boolean
  measured?: { width: number; height: number }
}

/** Per-node memo: the flow node of an unchanged graph node is the same object, so React Flow skips it. */
export class FlowCache {
  private nodes = new WeakMap<GNode, FlowNode>()
  private edges = new WeakMap<GLink, FlowEdge>()

  node(gn: GNode, deco: NodeDeco = {}): FlowNode {
    let f = this.nodes.get(gn)
    const m = deco.measured
    if (!f || !!f.selected !== !!deco.selected || f.measured?.width !== m?.width || f.measured?.height !== m?.height) {
      f = { id: nodeFlowId(gn.id), type: NODE_TYPE, position: { x: gn.pos[0], y: gn.pos[1] }, data: { gn } }
      if (deco.selected) f.selected = true
      if (m) f.measured = m
      this.nodes.set(gn, f)
    }
    return f
  }

  edge(lk: GLink, g: Graph, selected = false): FlowEdge {
    const type = pinType(g, lk.src_node, lk.src_pin)
    let f = this.edges.get(lk)
    if (!f || f.data.pin_type !== type || !!f.selected !== selected) {
      f = {
        id: linkFlowId(lk.id),
        source: nodeFlowId(lk.src_node),
        sourceHandle: handleId('out', lk.src_pin),
        target: nodeFlowId(lk.dst_node),
        targetHandle: handleId('in', lk.dst_pin),
        className: `pt-${type}`,
        data: { pin_type: type },
      }
      if (selected) f.selected = true
      this.edges.set(lk, f)
    }
    return f
  }
}

export function toFlow(
  g: Graph,
  cache: FlowCache = new FlowCache(),
  deco: { selected?: ReadonlySet<number>; selectedLinks?: ReadonlySet<number>; measured?: ReadonlyMap<string, { width: number; height: number }> } = {},
): { nodes: FlowNode[]; edges: FlowEdge[] } {
  return {
    nodes: g.nodes.map((n) => cache.node(n, { selected: deco.selected?.has(n.id), measured: deco.measured?.get(nodeFlowId(n.id)) })),
    edges: g.links.map((l) => cache.edge(l, g, deco.selectedLinks?.has(l.id))),
  }
}

/**
 * Rebuild a graph from flow nodes and edges: every node field (params, pins, bypass, ...) comes from `data.gn`, the
 * position from the flow, the links purely from the edge ids and handles. `base` supplies top-level keys.
 */
export function fromFlow(nodes: FlowNode[], edges: FlowEdge[], base: Graph = EMPTY_GRAPH): Graph {
  return {
    ...base,
    nodes: nodes.map((n) => {
      const id = parseNodeFlowId(n.id)
      if (id !== n.data.gn.id) throw new Error(`flow node ${n.id} carries graph node ${n.data.gn.id}`)
      return { ...n.data.gn, pos: [n.position.x, n.position.y] as [number, number] }
    }),
    links: edges.map((e) => ({
      id: parseLinkFlowId(e.id),
      src_node: parseNodeFlowId(e.source),
      src_pin: parseHandle(e.sourceHandle, 'out'),
      dst_node: parseNodeFlowId(e.target),
      dst_pin: parseHandle(e.targetHandle, 'in'),
    })),
  }
}

// -- id allocation -----------------------------------------------------------------------------------------------

/** Server defaults: nodes start at 1, pins at 100, links at 10000 (see `VisionGraph.from_dict`). */
export function nextIds(g: Graph): { node: number; pin: number; link: number } {
  let node = 0
  let pin = 99
  let link = 9999
  for (const n of g.nodes) {
    node = Math.max(node, n.id)
    for (const p of [...n.inputs, ...n.outputs]) pin = Math.max(pin, p.id)
  }
  for (const l of g.links) link = Math.max(link, l.id)
  return { node: node + 1, pin: pin + 1, link: link + 1 }
}

// -- edits -------------------------------------------------------------------------------------------------------

const snap = (n: number): number => Math.round(n)

export function moveNodes(g: Graph, to: Record<number, [number, number]>): Graph {
  let changed = false
  const nodes = g.nodes.map((n) => {
    const p = to[n.id]
    if (!p || (n.pos[0] === p[0] && n.pos[1] === p[1])) return n
    changed = true
    return { ...n, pos: [snap(p[0]), snap(p[1])] as [number, number] }
  })
  return changed ? { ...g, nodes } : g
}

function buildNode(info: NodeInfo, id: number, pinStart: number, pos: [number, number]): GNode {
  let pin = pinStart
  return {
    id,
    op: info.op,
    title: info.label,
    pos: [snap(pos[0]), snap(pos[1])],
    params: structuredClone(info.default_params) as Record<string, unknown>,
    bypass: false,
    inputs: info.inputs.map((p) => ({ id: pin++, name: p.name, kind: 'in' as const, pin_type: p.pin_type })),
    outputs: info.outputs.map((p) => ({ id: pin++, name: p.name, kind: 'out' as const, pin_type: p.pin_type })),
  }
}

export function addNode(g: Graph, info: NodeInfo, pos: [number, number]): { graph: Graph; id: number } {
  const ids = nextIds(g)
  return { graph: { ...g, nodes: [...g.nodes, buildNode(info, ids.node, ids.pin, pos)] }, id: ids.node }
}

export function removeNodes(g: Graph, ids: ReadonlySet<number>): Graph {
  if (!ids.size) return g
  return {
    ...g,
    nodes: g.nodes.filter((n) => !ids.has(n.id)),
    links: g.links.filter((l) => !ids.has(l.src_node) && !ids.has(l.dst_node)),
  }
}

export function removeLinks(g: Graph, ids: ReadonlySet<number>): Graph {
  return ids.size ? { ...g, links: g.links.filter((l) => !ids.has(l.id)) } : g
}

/** Would `src -> dst` close a loop? (A path dst ->* src exists, or they are the same node.) */
export function wouldCycle(g: Graph, src: number, dst: number): boolean {
  if (src === dst) return true
  const out = new Map<number, number[]>()
  for (const l of g.links) (out.get(l.src_node) ?? out.set(l.src_node, []).get(l.src_node)!).push(l.dst_node)
  const seen = new Set<number>()
  const stack = [dst]
  while (stack.length) {
    const n = stack.pop()!
    if (n === src) return true
    if (seen.has(n)) continue
    seen.add(n)
    stack.push(...(out.get(n) ?? []))
  }
  return false
}

/** Same rule as the ImGui editor: equal pin types, or image <-> mask; and no cycle. */
export function pinTypesCompatible(a: string, b: string): boolean {
  return a === b || (a !== 'text' && b !== 'text' && ['image', 'mask'].includes(a) && ['image', 'mask'].includes(b))
}

export function canConnect(g: Graph, srcNode: number, srcPin: number, dstNode: number, dstPin: number): boolean {
  if (srcNode === dstNode) return false
  const s = g.nodes.find((n) => n.id === srcNode)?.outputs.find((p) => p.id === srcPin)
  const d = g.nodes.find((n) => n.id === dstNode)?.inputs.find((p) => p.id === dstPin)
  if (!s || !d || !pinTypesCompatible(s.pin_type, d.pin_type)) return false
  return !wouldCycle(g, srcNode, dstNode)
}

/** Add a link; an input takes one link only, so an existing link into `dstPin` is replaced. Null when not allowed. */
export function connect(g: Graph, srcNode: number, srcPin: number, dstNode: number, dstPin: number): Graph | null {
  if (!canConnect(g, srcNode, srcPin, dstNode, dstPin)) return null
  const rest = g.links.filter((l) => l.dst_pin !== dstPin)
  const id = nextIds(g).link
  return { ...g, links: [...rest, { id, src_node: srcNode, src_pin: srcPin, dst_node: dstNode, dst_pin: dstPin }] }
}

/** Copy nodes (params deep-cloned, fresh ids and pins) and the links between them, shifted by `offset`. */
export function duplicateNodes(g: Graph, ids: ReadonlySet<number>, offset: [number, number] = [40, 40]): { graph: Graph; ids: number[] } {
  const ids0 = nextIds(g)
  let nid = ids0.node
  let pid = ids0.pin
  let lid = ids0.link
  const pinMap = new Map<number, number>()
  const nodeMap = new Map<number, number>()
  const copies: GNode[] = []
  for (const n of g.nodes) {
    if (!ids.has(n.id)) continue
    const c = structuredClone(n)
    nodeMap.set(n.id, nid)
    c.id = nid++
    c.pos = [n.pos[0] + offset[0], n.pos[1] + offset[1]]
    for (const p of [...c.inputs, ...c.outputs]) {
      pinMap.set(p.id, pid)
      p.id = pid++
    }
    copies.push(c)
  }
  const links: GLink[] = []
  for (const l of g.links) {
    if (ids.has(l.src_node) && ids.has(l.dst_node))
      links.push({ ...l, id: lid++, src_node: nodeMap.get(l.src_node)!, dst_node: nodeMap.get(l.dst_node)!, src_pin: pinMap.get(l.src_pin)!, dst_pin: pinMap.get(l.dst_pin)! })
  }
  return { graph: { ...g, nodes: [...g.nodes, ...copies], links: [...g.links, ...links] }, ids: copies.map((c) => c.id) }
}

export function setParam(g: Graph, nodeId: number, key: string, value: unknown): Graph {
  return { ...g, nodes: g.nodes.map((n) => (n.id === nodeId ? { ...n, params: { ...n.params, [key]: value } } : n)) }
}

/** Remove params from a node (legacy keys the server dropped after a patch to the param they overrode). */
export function dropParams(g: Graph, nodeId: number, keys: readonly string[]): Graph {
  if (!keys.length || !g.nodes.some((n) => n.id === nodeId && keys.some((k) => k in n.params))) return g
  return {
    ...g,
    nodes: g.nodes.map((n) => {
      if (n.id !== nodeId || !keys.some((k) => k in n.params)) return n
      const params = { ...n.params }
      for (const k of keys) delete params[k]
      return { ...n, params }
    }),
  }
}

export function setBypass(g: Graph, ids: ReadonlySet<number>, value?: boolean): Graph {
  return { ...g, nodes: g.nodes.map((n) => (ids.has(n.id) ? { ...n, bypass: value ?? !n.bypass } : n)) }
}

export function setTitle(g: Graph, nodeId: number, title: string): Graph {
  return { ...g, nodes: g.nodes.map((n) => (n.id === nodeId ? { ...n, title } : n)) }
}

// -- params ------------------------------------------------------------------------------------------------------

/** `visible_if: {param, in: [values]}`: the widget shows while that param (as displayed) has one of the values. */
export function paramVisible(spec: ParamSpec, shown: (key: string) => unknown): boolean {
  const vi = spec.visible_if as { param?: string; in?: unknown[] } | null | undefined
  if (!vi || vi.param == null) return true
  return (vi.in ?? []).some((v) => v === shown(vi.param!))
}

export interface ParamView {
  key: string
  spec: ParamSpec
  /** Value in force: the server's `effective_params` override, else the node's own value, else the default. */
  value: unknown
  /** The value shown comes from a legacy key that overrides this param (editing it clears the override). */
  overridden: boolean
  /** A number outside its spec range (legacy value): shown as it is, never clamped. */
  outOfRange: boolean
}

export function numberOutOfRange(spec: ParamSpec, v: unknown): boolean {
  if (spec.type !== 'int' && spec.type !== 'float') return false
  return typeof v === 'number' && ((spec.min != null && v < spec.min) || (spec.max != null && v > spec.max))
}

/** The inspector rows of a node, in spec order, honouring `visible_if` and the effective overrides. */
export function paramViews(node: GNode, info: NodeInfo | undefined, effective: Record<string, unknown> | undefined): ParamView[] {
  if (!info) return []
  const shownValue = (k: string): unknown => (effective && k in effective ? effective[k] : k in node.params ? node.params[k] : info.default_params[k])
  const out: ParamView[] = []
  for (const [key, spec] of Object.entries(info.params_spec)) {
    if (!paramVisible(spec, shownValue)) continue
    const value = shownValue(key)
    out.push({ key, spec, value, overridden: !!effective && key in effective, outOfRange: numberOutOfRange(spec, value) })
  }
  return out
}

/** Slider geometry of a spec'd number. `odd` ints step by 2 from the first odd value >= min, so every stop is valid. */
export function sliderRange(spec: ParamSpec): { min: number; max: number; step: number } {
  const min = spec.min ?? 0
  const max = spec.max ?? 100
  const step = spec.step ?? (spec.type === 'int' ? 1 : 0.01)
  if (spec.odd) {
    const m = min % 2 === 0 ? min + 1 : min
    return { min: m, max: max % 2 === 0 ? max - 1 : max, step: 2 }
  }
  return { min, max, step }
}

/** Make a user-entered number valid for the spec (int rounding, odd), without ever touching untouched values. */
export function coerceNumber(spec: ParamSpec, v: number): number {
  let n = spec.type === 'int' ? Math.round(v) : v
  if (spec.odd && n % 2 === 0) n = n + 1 <= (spec.max ?? Infinity) ? n + 1 : n - 1
  return n
}

export function paramLabel(key: string, spec: ParamSpec): string {
  return spec.label ?? key.replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase())
}

// -- pins --------------------------------------------------------------------------------------------------------

/** Monochrome pin glyphs: the type is told by shape and fill, never by colour. */
export const PIN_SHAPES: Record<string, 'circle' | 'square' | 'diamond' | 'ring'> = {
  image: 'circle',
  mask: 'square',
  contours: 'diamond',
  text: 'ring',
}
export const pinShape = (t: string): 'circle' | 'square' | 'diamond' | 'ring' => PIN_SHAPES[t] ?? 'circle'

/** Edge dash pattern per pin type (SVG `stroke-dasharray`); `undefined` = solid. */
export const EDGE_DASH: Record<string, string | undefined> = { image: undefined, mask: '6 3', contours: '2 3', text: '8 3 2 3' }

// -- misc --------------------------------------------------------------------------------------------------------

/** Group the catalog for the add-node picker, categories in first-seen order. */
export function groupCatalog(nodes: NodeInfo[]): { category: string; nodes: NodeInfo[] }[] {
  const by = new Map<string, NodeInfo[]>()
  for (const n of nodes) (by.get(n.category) ?? by.set(n.category, []).get(n.category)!).push(n)
  return [...by].map(([category, ns]) => ({ category, nodes: ns }))
}

/** `detail` of a FastAPI error body as a list of messages (string, string[] or pydantic issue objects). */
export function errorList(error: unknown): string[] {
  const d = (error as { detail?: unknown } | undefined)?.detail
  if (typeof d === 'string') return [d]
  if (Array.isArray(d))
    return d.map((e) => (typeof e === 'string' ? e : String((e as { msg?: unknown }).msg ?? JSON.stringify(e)))).filter(Boolean)
  return []
}

/** Graph bounding box centre, for placing a node near the middle of an existing graph. */
export function nextFreePos(g: Graph, near: [number, number]): [number, number] {
  let [x, y] = near
  const taken = (px: number, py: number) => g.nodes.some((n) => Math.abs(n.pos[0] - px) < 30 && Math.abs(n.pos[1] - py) < 30)
  while (taken(x, y)) {
    x += 30
    y += 30
  }
  return [x, y]
}
