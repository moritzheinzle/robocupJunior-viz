import { describe, expect, it } from 'vitest'
import {
  addNode,
  asGraph,
  canConnect,
  connect,
  dropParams,
  duplicateNodes,
  fromFlow,
  handleId,
  moveNodes,
  nextIds,
  paramViews,
  parseHandle,
  pinShape,
  removeNodes,
  setParam,
  sliderRange,
  toFlow,
  FlowCache,
  wouldCycle,
  coerceNumber,
  type Graph,
  type NodeInfo,
  type ParamSpec,
} from './model'
import { cleanPresetName } from './presets'
import { roiBoxes } from './meta'

const pin = (id: number, kind: 'in' | 'out', pin_type = 'image') => ({ id, name: `${kind}${id}`, kind, pin_type })

/** A graph shaped like a saved pipeline: legacy keys without a spec, float positions, extra node fields. */
const sample = (): Graph => ({
  nodes: [
    { id: 1, op: 'source', title: 'Source', pos: [10.5, 20], params: { mode: 0 }, bypass: false, inputs: [], outputs: [pin(100, 'out')] },
    { id: 2, op: 'threshold', title: 'Thresh', pos: [200, 20], params: { mode: 1, thresh: 300 }, bypass: true, inputs: [pin(101, 'in')], outputs: [pin(102, 'out', 'mask')], note: 'kept' },
    {
      id: 7,
      op: 'ellipse_filter',
      title: 'Ellipse',
      pos: [400, 20],
      params: { min_circularity: 0.5, min_circ: 0.8, min_inner_contrast: 12 },
      bypass: false,
      inputs: [pin(103, 'in', 'contours'), pin(104, 'in', 'mask')],
      outputs: [pin(105, 'out', 'contours')],
    },
  ],
  links: [
    { id: 10000, src_node: 1, src_pin: 100, dst_node: 2, dst_pin: 101 },
    { id: 10005, src_node: 2, src_pin: 102, dst_node: 7, dst_pin: 104 },
  ],
  extra: { keep: true },
})

describe('graph <-> React Flow', () => {
  it('round-trips every node field, param, pin id and link id', () => {
    const g = sample()
    const flow = toFlow(g)
    const back = fromFlow(flow.nodes, flow.edges, g)
    expect(back).toEqual(g)
    expect(back.nodes[2].params).toEqual({ min_circularity: 0.5, min_circ: 0.8, min_inner_contrast: 12 })
    expect(back.nodes[1].note).toBe('kept')
    expect(back.links.map((l) => l.id)).toEqual([10000, 10005])
    expect(back.extra).toEqual({ keep: true })
  })

  it('maps pins to string handles and back', () => {
    const flow = toFlow(sample())
    expect(flow.edges[0]).toMatchObject({ id: 'l10000', source: 'n1', sourceHandle: 'out:100', target: 'n2', targetHandle: 'in:101' })
    expect(parseHandle(flow.edges[1].targetHandle, 'in')).toBe(104)
    expect(handleId('out', 5)).toBe('out:5')
    expect(() => parseHandle('in:5', 'out')).toThrow()
    expect(() => parseHandle(null, 'in')).toThrow()
  })

  it('takes positions from the flow and ignores nothing else', () => {
    const g = sample()
    const flow = toFlow(g)
    flow.nodes[1] = { ...flow.nodes[1], position: { x: 5, y: 6 } }
    const back = fromFlow(flow.nodes, flow.edges, g)
    expect(back.nodes[1].pos).toEqual([5, 6])
    expect(back.nodes[1].params).toEqual(g.nodes[1].params)
  })

  it('rebuilds links purely from edge ids and handles', () => {
    const g = sample()
    const flow = toFlow(g)
    const edges = flow.edges.map((e) => ({ ...e, data: { pin_type: 'bogus' } }))
    expect(fromFlow(flow.nodes, edges, g).links).toEqual(g.links)
  })

  it('keeps flow node identity while another node changes', () => {
    const cache = new FlowCache()
    const g = sample()
    const a = toFlow(g, cache)
    const moved = moveNodes(g, { 2: [300, 300] })
    const b = toFlow(moved, cache)
    expect(b.nodes[0]).toBe(a.nodes[0])
    expect(b.nodes[2]).toBe(a.nodes[2])
    expect(b.nodes[1]).not.toBe(a.nodes[1])
    expect(b.edges[0]).toBe(a.edges[0])
  })

  it('marks selection without touching the graph', () => {
    const g = sample()
    const flow = toFlow(g, new FlowCache(), { selected: new Set([2]), selectedLinks: new Set([10005]) })
    expect(flow.nodes.map((n) => !!n.selected)).toEqual([false, true, false])
    expect(flow.edges.map((e) => !!e.selected)).toEqual([false, true])
  })

  it('styles edges by source pin type', () => {
    expect(toFlow(sample()).edges.map((e) => e.className)).toEqual(['pt-image', 'pt-mask'])
    expect(['image', 'mask', 'contours', 'text'].map(pinShape)).toEqual(['circle', 'square', 'diamond', 'ring'])
  })

  it('asGraph tolerates a missing document', () => {
    expect(asGraph(undefined)).toEqual({ nodes: [], links: [] })
  })
})

const info = (op: string): NodeInfo => ({
  op,
  category: 'Test',
  label: op,
  inputs: [{ name: 'In', pin_type: 'image' }],
  outputs: [{ name: 'Out', pin_type: 'image' }],
  default_params: { k: 3, nested: { a: 1 } },
  params_spec: {},
})

describe('graph edits', () => {
  it('allocates ids above everything in use', () => {
    expect(nextIds(sample())).toEqual({ node: 8, pin: 106, link: 10006 })
    expect(nextIds({ nodes: [], links: [] })).toEqual({ node: 1, pin: 100, link: 10000 })
  })

  it('adds a node with fresh pins and cloned defaults', () => {
    const { graph, id } = addNode(sample(), info('blur'), [3.4, 4.6])
    const n = graph.nodes.find((x) => x.id === id)!
    expect(id).toBe(8)
    expect(n.inputs[0].id).toBe(106)
    expect(n.outputs[0].id).toBe(107)
    expect(n.pos).toEqual([3, 5])
    expect(n.params).toEqual({ k: 3, nested: { a: 1 } })
  })

  it('deletes nodes with their links and leaves the rest alone', () => {
    const g = removeNodes(sample(), new Set([2]))
    expect(g.nodes.map((n) => n.id)).toEqual([1, 7])
    expect(g.links).toEqual([])
  })

  it('connects compatible pins, replaces the link into a taken input and refuses cycles and bad types', () => {
    const g = sample()
    // contours output -> contours input is fine; image -> contours is not
    expect(canConnect(g, 1, 100, 7, 103)).toBe(false)
    // mask output into an image input (image <-> mask is allowed): node 7 has no image input, use node 2
    expect(canConnect(g, 2, 102, 2, 101)).toBe(false) // self
    expect(wouldCycle(g, 7, 1)).toBe(true)
    expect(wouldCycle(g, 1, 7)).toBe(false)
    const withSecondSource = addNode(g, info('source2'), [0, 100]).graph
    const src2 = withSecondSource.nodes[3]
    const c = connect(withSecondSource, src2.id, src2.outputs[0].id, 2, 101)!
    expect(c.links.filter((l) => l.dst_pin === 101)).toHaveLength(1)
    expect(c.links.find((l) => l.dst_pin === 101)!.src_node).toBe(src2.id)
    expect(connect(g, 7, 105, 1, 100)).toBeNull()
  })

  it('duplicates nodes with new ids, copies internal links, deep-clones params', () => {
    const g = sample()
    const { graph, ids } = duplicateNodes(g, new Set([1, 2]))
    expect(ids).toEqual([8, 9])
    const [a, b] = graph.nodes.slice(3)
    expect(a.pos).toEqual([50.5, 60])
    expect(new Set(graph.nodes.flatMap((n) => [...n.inputs, ...n.outputs].map((p) => p.id))).size).toBe(9)
    const link = graph.links[2]
    expect(link).toMatchObject({ src_node: 8, dst_node: 9, src_pin: a.outputs[0].id, dst_pin: b.inputs[0].id })
    expect(graph.links).toHaveLength(3)
    b.params.thresh = 1
    expect(g.nodes[1].params.thresh).toBe(300)
    expect(b.bypass).toBe(true)
  })

  it('moves and sets params immutably, touching only what changed', () => {
    const g = sample()
    expect(moveNodes(g, { 1: [10.5, 20] })).toBe(g)
    const h = setParam(g, 2, 'thresh', 9)
    expect(h.nodes[1].params).toEqual({ mode: 1, thresh: 9 })
    expect(h.nodes[0]).toBe(g.nodes[0])
    expect(g.nodes[1].params.thresh).toBe(300)
    expect(dropParams(h, 7, ['min_circ']).nodes[2].params).toEqual({ min_circularity: 0.5, min_inner_contrast: 12 })
    expect(dropParams(h, 7, ['nope'])).toBe(h)
  })
})

const spec = (o: Partial<ParamSpec>): ParamSpec => ({ type: 'int', odd: false, options: [], ...o }) as ParamSpec

describe('param views', () => {
  const ellipse: NodeInfo = {
    ...info('ellipse_filter'),
    default_params: { min_circularity: 0.6, mode: 0, thresh: 100 },
    params_spec: {
      min_circularity: spec({ type: 'float', min: 0, max: 1, step: 0.01 }),
      mode: spec({ type: 'enum', options: [{ value: 0, label: 'a' }, { value: 1, label: 'b' }] }),
      thresh: spec({ min: 0, max: 255, visible_if: { param: 'mode', in: [0, 1] } }),
    },
  }

  it('shows the value in force for a param a legacy key overrides', () => {
    const g = sample()
    const node = g.nodes[2]
    const [v] = paramViews(node, ellipse, { min_circularity: 0.8 })
    expect(v).toMatchObject({ key: 'min_circularity', value: 0.8, overridden: true })
    expect(node.params.min_circularity).toBe(0.5) // the stored value is untouched
    expect(paramViews(node, ellipse, undefined)[0]).toMatchObject({ value: 0.5, overridden: false })
  })

  it('does not clamp legacy out-of-range values and flags them', () => {
    const node = { ...sample().nodes[1], params: { mode: 0, thresh: 300 } }
    const v = paramViews(node, ellipse, undefined).find((x) => x.key === 'thresh')!
    expect(v.value).toBe(300)
    expect(v.outOfRange).toBe(true)
  })

  it('hides params whose visible_if does not hold, using the displayed value', () => {
    const node = { ...sample().nodes[1], params: { mode: 2, thresh: 5 } }
    expect(paramViews(node, ellipse, undefined).map((x) => x.key)).toEqual(['min_circularity', 'mode'])
    expect(paramViews({ ...node, params: { thresh: 5 } }, ellipse, undefined).map((x) => x.key)).toContain('thresh') // default mode 0
  })

  it('falls back to the default when a node lacks the key, without writing it', () => {
    const node = { ...sample().nodes[1], params: {} }
    expect(paramViews(node, ellipse, undefined)[0].value).toBe(0.6)
    expect(node.params).toEqual({})
  })

  it('odd ints step by 2 over odd bounds and user values snap to odd', () => {
    const k = spec({ min: 2, max: 10, step: 1, odd: true })
    expect(sliderRange(k)).toEqual({ min: 3, max: 9, step: 2 })
    expect(coerceNumber(k, 4)).toBe(5)
    expect(coerceNumber(k, 10)).toBe(9)
    expect(coerceNumber(spec({ min: 0, max: 5 }), 2.6)).toBe(3)
  })
})

describe('misc', () => {
  it('cleans preset names like the server', () => {
    expect(cleanPresetName('  my pipe/line.json ')).toBe('my pipe_line')
    expect(cleanPresetName('..')).toBe('')
    expect(cleanPresetName('a-b_c 1')).toBe('a-b_c 1')
  })

  it('scales ROI boxes from source pixels to the preview picture', () => {
    const meta = { src_w: 640, src_h: 480, boxes: [{ x0: 320, y0: 240, x1: 160, y1: 0, label: 'H', conf: 0.5 }] } as never
    expect(roiBoxes(meta, { w: 320, h: 240 })).toEqual([{ x: 80, y: 0, w: 80, h: 120, text: 'H 50%', labelY: 133 }])
  })
})
