import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createEditor, type EditorIO, type ParamPatchResult, type Result } from './editor'
import type { Graph, NodeInfo, TabDetail } from './model'

const ok = <T>(data: T): Result<T> => ({ ok: true, status: 200, errors: [], data })
const fail = <T>(status: number, ...errors: string[]): Result<T> => ({ ok: false, status, errors, data: undefined as T })

const pin = (id: number, kind: 'in' | 'out') => ({ id, name: `${kind}${id}`, kind, pin_type: 'image' })
const graph = (): Graph => ({
  nodes: [
    { id: 1, op: 'a', pos: [0, 0], params: { k: 1 }, inputs: [], outputs: [pin(100, 'out')] },
    { id: 2, op: 'b', pos: [100, 0], params: { min_circularity: 0.5, min_circ: 0.8 }, inputs: [pin(101, 'in')], outputs: [] },
  ],
  links: [],
})
const detail = (g: Graph, rev: number, extra: Partial<TabDetail> = {}): TabDetail =>
  ({ id: 't1', name: 'T', rev, source: { kind: 'sim.left', sample: 0 }, nodes: g.nodes.length, links: g.links.length, graph: g, effective_params: {}, stream_src: 'vision.src:t1', stream_out: 'vision.out:t1', source_status: '', ...extra }) as TabDetail
const info: NodeInfo = { op: 'c', category: 'x', label: 'C', inputs: [{ name: 'In', pin_type: 'image' }], outputs: [], default_params: {}, params_spec: {} }

function setup() {
  const puts: { graph: Graph; baseRev: number }[] = []
  const calls: string[] = []
  const notes: string[] = []
  let rev = 5
  const io: EditorIO = {
    putGraph: vi.fn(async (_t, g, baseRev) => {
      calls.push('put')
      puts.push({ graph: g, baseRev })
      return ok(detail(g, ++rev))
    }),
    getTab: vi.fn(async () => ok(detail(graph(), 42, { effective_params: { '2': { min_circularity: 0.8 } } }))),
    patchParam: vi.fn(async (_t, node, key, value) => {
      calls.push('patch')
      return ok<ParamPatchResult>({ rev: ++rev, node, key, value, dropped: [], effective_params: {} })
    }),
    patchTab: vi.fn(async () => ok(detail(graph(), rev + 1))),
    wsPatch: vi.fn(() => void calls.push('ws')),
    notify: (_k, t) => void notes.push(t),
  }
  const store = createEditor(io, { raf: (cb) => cb(), structMs: 10, posMs: 100, retryMs: 50 })
  store.getState().open(detail(graph(), rev, { effective_params: { '2': { min_circularity: 0.8 } } }))
  return { io, store, puts, calls, notes, setRev: (r: number) => (rev = r) }
}

beforeEach(() => vi.useFakeTimers())
afterEach(() => vi.useRealTimers())

describe('editor commits', () => {
  it('debounces position commits into one PUT carrying base_rev', async () => {
    const { store, puts } = setup()
    for (let i = 1; i <= 30; i++) store.getState().move({ 1: [i, i] })
    expect(store.getState().status).toBe('pending')
    await vi.advanceTimersByTimeAsync(99)
    expect(puts).toHaveLength(0)
    await vi.advanceTimersByTimeAsync(5)
    expect(puts).toHaveLength(1)
    expect(puts[0].baseRev).toBe(5)
    expect(puts[0].graph.nodes[0].pos).toEqual([30, 30])
    expect(store.getState()).toMatchObject({ status: 'saved', rev: 6 })
  })

  it('commits structural edits quickly and sends the new revision next time', async () => {
    const { store, puts } = setup()
    store.getState().addNode(info, [5, 5])
    await vi.advanceTimersByTimeAsync(20)
    store.getState().removeSelection()
    await vi.advanceTimersByTimeAsync(20)
    expect(puts.map((p) => p.baseRev)).toEqual([5, 6])
    expect(puts[0].graph.nodes).toHaveLength(3)
    expect(puts[1].graph.nodes).toHaveLength(2)
  })

  it('does not let an in-flight response clobber a newer local edit', async () => {
    const { store, io, puts } = setup()
    let release!: (r: Result<TabDetail>) => void
    ;(io.putGraph as ReturnType<typeof vi.fn>).mockImplementationOnce((_t: string, g: Graph, baseRev: number) => {
      puts.push({ graph: g, baseRev })
      return new Promise((res) => (release = res))
    })
    store.getState().move({ 1: [1, 1] })
    await vi.advanceTimersByTimeAsync(120) // first PUT in flight
    store.getState().addNode(info, [9, 9]) // newer local edit
    const stale = graph()
    stale.nodes[0].pos = [1, 1]
    release(ok(detail(stale, 6)))
    await vi.advanceTimersByTimeAsync(0)
    expect(store.getState().graph.nodes).toHaveLength(3) // kept
    expect(store.getState().rev).toBe(6)
    await vi.advanceTimersByTimeAsync(30)
    expect(puts).toHaveLength(2)
    expect(puts[1].baseRev).toBe(6)
    expect(puts[1].graph.nodes).toHaveLength(3)
  })

  it('uses the long move debounce again after a structural edit was saved', async () => {
    const { store, puts } = setup()
    store.getState().addNode(info, [5, 5])
    await vi.advanceTimersByTimeAsync(20)
    expect(puts).toHaveLength(1)
    store.getState().move({ 1: [7, 7] })
    await vi.advanceTimersByTimeAsync(50)
    expect(puts).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(60)
    expect(puts).toHaveLength(2)
  })

  const holdPatch = (io: EditorIO) => {
    let release!: () => void
    ;(io.patchParam as ReturnType<typeof vi.fn>).mockImplementationOnce(
      (_t: string, node: number, key: string, value: unknown) =>
        new Promise((res) => (release = () => res(ok<ParamPatchResult>({ rev: 6, node, key, value, dropped: [], effective_params: {} })))),
    )
    return () => release()
  }

  it('a finishing param commit does not end a newer drag of the same param', async () => {
    const { store, io, puts } = setup()
    const release = holdPatch(io)
    store.getState().paramCommit(1, 'k', 2)
    await vi.advanceTimersByTimeAsync(1)
    store.getState().paramLive(1, 'k', 3)
    store.getState().move({ 1: [7, 7] })
    release()
    await vi.advanceTimersByTimeAsync(200)
    expect(puts).toHaveLength(0) // the PUT waits for the open drag
  })

  it('reloads when a queued param patch lands after the local graph was replaced', async () => {
    const { store, io } = setup()
    const release = holdPatch(io)
    store.getState().paramCommit(1, 'k', 2)
    await vi.advanceTimersByTimeAsync(1)
    store.getState().open(detail(graph(), 9))
    release()
    await vi.advanceTimersByTimeAsync(0)
    expect(store.getState().rev).toBe(42)
  })

  it('on 409 refetches, replaces the local graph and tells the user, without a second PUT', async () => {
    const { store, io, puts, notes } = setup()
    ;(io.putGraph as ReturnType<typeof vi.fn>).mockResolvedValueOnce(fail(409, 'tab t1 is at revision 9, not 5'))
    store.getState().addNode(info, [5, 5])
    await vi.advanceTimersByTimeAsync(30)
    expect(io.getTab).toHaveBeenCalledOnce()
    expect(store.getState().graph.nodes).toHaveLength(2)
    expect(store.getState().rev).toBe(42)
    expect(notes[0]).toMatch(/changed elsewhere/)
    await vi.advanceTimersByTimeAsync(500)
    expect(puts).toHaveLength(0)
    expect(store.getState().status).toBe('saved')
  })

  it('on 422 shows the server errors and restores the server graph', async () => {
    const { store, io } = setup()
    ;(io.putGraph as ReturnType<typeof vi.fn>).mockResolvedValueOnce(fail(422, 'graph contains a cycle', 'node 2: bad'))
    store.getState().addNode(info, [5, 5])
    await vi.advanceTimersByTimeAsync(30)
    const s = store.getState()
    expect(s.errors).toEqual(['graph contains a cycle', 'node 2: bad'])
    expect(s.graph.nodes).toHaveLength(2)
    expect(s.status).toBe('saved')
    s.dismissErrors()
    expect(store.getState().errors).toEqual([])
  })

  it('retries after a network failure and keeps the local edit', async () => {
    const { store, io, puts } = setup()
    ;(io.putGraph as ReturnType<typeof vi.fn>).mockResolvedValueOnce(fail(0, 'network error'))
    store.getState().addNode(info, [5, 5])
    await vi.advanceTimersByTimeAsync(30)
    expect(store.getState()).toMatchObject({ status: 'error' })
    expect(store.getState().graph.nodes).toHaveLength(3)
    await vi.advanceTimersByTimeAsync(60)
    expect(puts).toHaveLength(1)
    expect(store.getState().status).toBe('saved')
  })
})

describe('editor param edits', () => {
  it('streams drags over WS, holds PUTs until the commit, then PUTs with the revision the patch returned', async () => {
    const { store, calls, puts } = setup()
    store.getState().addNode(info, [5, 5]) // a PUT is due ...
    store.getState().paramLive(1, 'k', 2)
    store.getState().paramLive(1, 'k', 3)
    await vi.advanceTimersByTimeAsync(50) // ... but a drag is open
    expect(puts).toHaveLength(0)
    expect(calls.filter((c) => c === 'ws').length).toBeGreaterThan(0)
    store.getState().paramCommit(1, 'k', 4)
    await vi.advanceTimersByTimeAsync(50)
    expect(calls.slice(-2)).toEqual(['patch', 'put'])
    expect(puts[0].baseRev).toBe(6) // from the patch result
    expect(puts[0].graph.nodes[0].params.k).toBe(4)
  })

  it('an edit to an overridden param clears the override and applies the server drop of the legacy key', async () => {
    const { store, io } = setup()
    expect(store.getState().effective['2']).toEqual({ min_circularity: 0.8 })
    ;(io.patchParam as ReturnType<typeof vi.fn>).mockResolvedValueOnce(ok({ rev: 6, node: 2, key: 'min_circularity', value: 0.3, dropped: ['min_circ'], effective_params: {} }))
    store.getState().paramLive(2, 'min_circularity', 0.3)
    expect(store.getState().effective['2']).toBeUndefined()
    store.getState().paramCommit(2, 'min_circularity', 0.3)
    await vi.advanceTimersByTimeAsync(5)
    expect(store.getState().graph.nodes[1].params).toEqual({ min_circularity: 0.3 })
    expect(store.getState().rev).toBe(6)
  })

  it('never writes a param the user did not edit (legacy values survive a structural PUT)', async () => {
    const { store, puts } = setup()
    store.getState().addNode(info, [5, 5])
    await vi.advanceTimersByTimeAsync(30)
    expect(puts[0].graph.nodes[1].params).toEqual({ min_circularity: 0.5, min_circ: 0.8 })
  })

  it('restores the server value when a param patch is rejected', async () => {
    const { store, io, notes } = setup()
    ;(io.patchParam as ReturnType<typeof vi.fn>).mockResolvedValueOnce(fail(422, 'k: 99 is outside [0, 10]'))
    store.getState().paramCommit(1, 'k', 99)
    expect(store.getState().graph.nodes[0].params.k).toBe(99)
    await vi.advanceTimersByTimeAsync(5)
    expect(notes[0]).toMatch(/outside/)
    expect(store.getState().graph.nodes[0].params.k).toBe(1)
  })

  it('stale open drags stop blocking commits', async () => {
    const { store, puts } = setup()
    store.getState().paramLive(1, 'k', 2)
    store.getState().addNode(info, [5, 5])
    await vi.advanceTimersByTimeAsync(6000)
    expect(puts).toHaveLength(1)
  })
})

describe('editor structure', () => {
  it('connect replaces a taken input, rejects cycles, and duplicate/delete keep the selection coherent', async () => {
    const { store, puts } = setup()
    expect(store.getState().connect(1, 100, 2, 101)).toBe(true)
    expect(store.getState().connect(2, 999, 1, 100)).toBe(false)
    store.getState().select([1])
    store.getState().duplicateSelection()
    expect(store.getState().selection).toEqual([3])
    store.getState().removeSelection()
    expect(store.getState().selection).toEqual([])
    await vi.advanceTimersByTimeAsync(30)
    expect(puts).toHaveLength(1)
    expect(puts[0].graph.links).toHaveLength(1)
  })

  it('opening another tab discards pending timers of the previous one', async () => {
    const { store, puts } = setup()
    store.getState().move({ 1: [9, 9] })
    store.getState().open({ ...detail(graph(), 1), id: 't2' } as TabDetail)
    await vi.advanceTimersByTimeAsync(500)
    expect(puts).toHaveLength(0)
    expect(store.getState().tabId).toBe('t2')
  })

  it('flush commits right away', async () => {
    const { store, puts } = setup()
    store.getState().move({ 1: [9, 9] })
    await store.getState().flush()
    expect(puts).toHaveLength(1)
  })
})
