/**
 * The editing session of one Vision tab: the local graph plus the machinery that keeps it in step with the server.
 *
 * - The local graph is what the user sees and edits (optimistic). Structural edits and moves are committed with a
 *   full `PUT .../graph` guarded by `base_rev`; position-only edits are debounced.
 * - Param edits stream over WS `patch` while dragging and finish with one REST param patch (which also returns the
 *   server revision, so the next PUT has a current `base_rev`). A PUT never goes out while a param edit is open.
 * - Every REST call runs through one queue, so a response can never be applied out of order. A response never
 *   replaces the local graph when the user edited in the meantime (`seq` moved on); only a 409 or 422 does, and
 *   then the server graph is fetched again and the user is told.
 */
import { create } from 'zustand'
import {
  addNode,
  asGraph,
  connect,
  dropParams,
  duplicateNodes,
  EMPTY_GRAPH,
  moveNodes,
  nextFreePos,
  removeLinks,
  removeNodes,
  setBypass,
  setParam,
  type Graph,
  type NodeInfo,
  type TabDetail,
} from './model'

/** Outcome of one REST call. (The project compiles without `strict`, so this is a plain shape, not a union.) */
export interface Result<T> {
  ok: boolean
  /** HTTP status; 0 when the request never got an answer. */
  status: number
  errors: string[]
  data: T
}

export interface ParamPatchResult {
  rev: number
  node: number
  key: string
  value: unknown
  dropped: string[]
  effective_params: Record<string, unknown>
}

export interface TabMetaPatch {
  name?: string
  source?: { kind: string; dataset?: string | null; sample: number }
  inspect_node?: number
  clear_inspect?: boolean
  active?: boolean
}

export interface EditorIO {
  putGraph(tab: string, graph: Graph, baseRev: number): Promise<Result<TabDetail>>
  getTab(tab: string): Promise<Result<TabDetail>>
  patchParam(tab: string, node: number, key: string, value: unknown): Promise<Result<ParamPatchResult>>
  patchTab(tab: string, body: TabMetaPatch): Promise<Result<TabDetail>>
  /** Fire and forget live drag value (WS). */
  wsPatch(tab: string, node: number, key: string, value: unknown): void
  /** User-facing messages. */
  notify(kind: 'error' | 'info', text: string): void
}

export type SaveStatus = 'idle' | 'pending' | 'saving' | 'saved' | 'error'

/** Tab fields outside the graph. */
export interface TabInfo {
  name: string
  source: { kind: string; dataset?: string | null; sample: number }
  /** Why the source delivers nothing right now ("" = fine). */
  sourceStatus: string
  streamSrc: string
  streamOut: string
}

const tabInfo = (d: TabDetail): TabInfo => ({ name: d.name, source: d.source, sourceStatus: d.source_status ?? '', streamSrc: d.stream_src, streamOut: d.stream_out })

export interface EditorState {
  tabId: string | null
  tab: TabInfo | null
  graph: Graph
  rev: number
  /** node id (string) -> {param: value in force} for params a legacy key overrides. */
  effective: Record<string, Record<string, unknown>>
  inspect: number | null
  selection: number[]
  status: SaveStatus
  /** Problems of the last rejected commit (422), shown until dismissed or the next successful save. */
  errors: string[]
  open(d: TabDetail): void
  close(): void
  select(ids: number[]): void
  dismissErrors(): void
  /** Apply a pure graph edit. `pos` edits are debounced longer than structural ones. */
  edit(fn: (g: Graph) => Graph, kind?: 'struct' | 'pos'): void
  move(to: Record<number, [number, number]>): void
  addNode(info: NodeInfo, pos: [number, number]): number
  removeSelection(): void
  removeLinks(ids: number[]): void
  connect(srcNode: number, srcPin: number, dstNode: number, dstPin: number): boolean
  duplicateSelection(): void
  toggleBypass(): void
  paramLive(node: number, key: string, value: unknown): void
  paramCommit(node: number, key: string, value: unknown): void
  paramSet(node: number, key: string, value: unknown): void
  setInspect(node: number | null): void
  setSource(src: NonNullable<TabMetaPatch['source']>): Promise<void>
  rename(name: string): Promise<void>
  /** Commit pending edits now; resolves when the queue is idle. */
  flush(): Promise<void>
}

export interface EditorOptions {
  /** Debounce (ms) for structural edits and for moves. */
  structMs?: number
  posMs?: number
  retryMs?: number
  /** Frame scheduler for live WS values (rAF in the browser). */
  raf?: (cb: () => void) => void
}

const defaultRaf = (cb: () => void) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(cb) : setTimeout(cb, 16))

export function createEditor(io: EditorIO, opts: EditorOptions = {}) {
  const structMs = opts.structMs ?? 60
  const posMs = opts.posMs ?? 400
  const retryMs = opts.retryMs ?? 3000
  const raf = opts.raf ?? defaultRaf

  let timer: ReturnType<typeof setTimeout> | undefined
  let urgent = false
  let queue: Promise<unknown> = Promise.resolve()
  let savedSeq = 0
  let seq = 0
  let generation = 0
  let retries = 0
  /** Open param edits (id -> start time). A stale entry (a drag whose commit never came) stops blocking after 5 s. */
  const live = new Map<string, number>()
  const liveBusy = () => {
    const now = Date.now()
    for (const [k, t] of live) if (now - t > 5000) live.delete(k)
    return live.size > 0
  }
  const liveLatest = new Map<string, { node: number; key: string; value: unknown }>()
  let liveScheduled = false

  const enqueue = <T>(fn: () => Promise<T>): Promise<T> => {
    const p = queue.then(fn, fn)
    queue = p.catch(() => undefined)
    return p
  }

  const useEditor = create<EditorState>((set, get) => {
    const schedule = (ms: number) => {
      clearTimeout(timer)
      timer = setTimeout(() => void enqueue(commit), ms)
    }

    /** Replace the local state with the server's (after 409/422/failed patch). */
    const adopt = (d: TabDetail) => {
      generation++
      seq = savedSeq = 0
      set({ tab: tabInfo(d), graph: asGraph(d.graph), rev: d.rev, effective: d.effective_params ?? {}, inspect: d.inspect_node ?? null, status: 'saved' })
      set((s) => ({ selection: s.selection.filter((id) => asGraph(d.graph).nodes.some((n) => n.id === id)) }))
    }

    const resync = async (tab: string, text: string, errors: string[]) => {
      const r = await io.getTab(tab)
      if (get().tabId !== tab) return
      if (r.ok) {
        adopt(r.data)
        set({ errors })
        io.notify('error', text)
      } else {
        set({ status: 'error', errors: [...errors, ...r.errors] })
        io.notify('error', `${text} The server graph could not be reloaded.`)
      }
    }

    const commit = async (): Promise<void> => {
      const s = get()
      if (!s.tabId || seq === savedSeq) return
      if (liveBusy()) return schedule(500) // a param edit is open: look again (its commit also reschedules, a lost one expires)
      const tab = s.tabId
      const sent = { seq, gen: generation }
      urgent = false // this PUT carries the structural edit: later moves get the longer debounce again
      set({ status: 'saving' })
      const r = await io.putGraph(tab, s.graph, s.rev)
      if (get().tabId !== tab || generation !== sent.gen) return
      if (r.ok) {
        savedSeq = sent.seq
        retries = 0
        set({ rev: r.data.rev, effective: r.data.effective_params ?? {}, errors: [], status: seq === sent.seq ? 'saved' : 'pending' })
        if (seq !== sent.seq) schedule(structMs)
      } else if (r.status === 409) {
        await resync(tab, 'This tab was changed elsewhere. Reloaded the latest version; your last edit was not saved.', [])
      } else if (r.status === 422) {
        await resync(tab, 'The server rejected the edit and restored its graph.', r.errors)
      } else {
        set({ status: 'error', errors: r.errors })
        if (retries++ < 5) schedule(retryMs)
        else io.notify('error', 'Could not save the graph. Further edits retry.')
      }
    }

    const markEdited = (kind: 'struct' | 'pos') => {
      seq++
      set({ status: 'pending' })
      urgent ||= kind === 'struct'
      schedule(urgent ? structMs : posMs)
    }

    const sendLive = () => {
      liveScheduled = false
      const tab = get().tabId
      if (!tab) return
      for (const v of liveLatest.values()) io.wsPatch(tab, v.node, v.key, v.value)
      liveLatest.clear()
    }

    const clearOverride = (node: number, key: string) => {
      const e = get().effective[String(node)]
      if (!e || !(key in e)) return
      const { [key]: _dropped, ...rest } = e
      void _dropped
      const next = { ...get().effective }
      if (Object.keys(rest).length) next[String(node)] = rest
      else delete next[String(node)]
      set({ effective: next })
    }

    const commitParam = async (tab: string, node: number, key: string, value: unknown, id: string, gen: number, startedAt: number) => {
      const r = await io.patchParam(tab, node, key, value)
      if (live.get(id) === startedAt) live.delete(id) // a newer drag of the same param stays open
      if (get().tabId !== tab) return
      if (generation !== gen) {
        // The local graph was reloaded while this patch was queued, so it may lack the value the server just applied.
        const d = await io.getTab(tab)
        if (d.ok && get().tabId === tab && seq === savedSeq && !liveBusy()) adopt(d.data)
        return
      }
      if (r.ok) {
        const eff = { ...get().effective }
        if (Object.keys(r.data.effective_params ?? {}).length) eff[String(node)] = r.data.effective_params
        else delete eff[String(node)]
        set((st) => ({ rev: r.data.rev, effective: eff, graph: dropParams(st.graph, node, r.data.dropped ?? []) }))
      } else {
        io.notify('error', r.errors[0] ?? 'The parameter was rejected.')
        const d = await io.getTab(tab)
        if (d.ok && get().tabId === tab && generation === gen) {
          const server = asGraph(d.data.graph).nodes.find((n) => n.id === node)
          set((st) => ({
            rev: d.data.rev,
            effective: d.data.effective_params ?? {},
            graph: server && key in server.params ? setParam(st.graph, node, key, server.params[key]) : st.graph,
          }))
        }
      }
      if (seq !== savedSeq && !liveBusy()) schedule(structMs)
    }

    const meta = async (body: TabMetaPatch, optimistic?: () => void): Promise<void> => {
      const tab = get().tabId
      if (!tab) return
      optimistic?.()
      clearTimeout(timer)
      await enqueue(commit) // pending graph edits first, so the response below describes a graph we know
      const gen = generation
      const before = get().rev
      const r = await enqueue(() => io.patchTab(tab, body))
      if (get().tabId !== tab || generation !== gen) return
      if (!r.ok) {
        io.notify('error', r.errors[0] ?? 'Update failed.')
        const d = await io.getTab(tab)
        if (d.ok && get().tabId === tab) set({ inspect: d.data.inspect_node ?? null })
        return
      }
      // A meta change bumps the revision. If more than that happened, someone else edited the graph: compare.
      if (r.data.rev === before + 1 || JSON.stringify(asGraph(r.data.graph)) === JSON.stringify(get().graph)) {
        set({ rev: r.data.rev, effective: r.data.effective_params ?? {}, inspect: r.data.inspect_node ?? null, tab: tabInfo(r.data) })
      } else {
        adopt(r.data)
        io.notify('error', 'This tab was changed elsewhere. Reloaded the latest version.')
      }
    }

    return {
      tabId: null,
      tab: null,
      graph: EMPTY_GRAPH,
      rev: 0,
      effective: {},
      inspect: null,
      selection: [],
      status: 'idle',
      errors: [],

      open(d) {
        clearTimeout(timer)
        urgent = false
        liveLatest.clear()
        live.clear()
        retries = 0
        generation++
        seq = savedSeq = 0
        const g = asGraph(d.graph)
        set((s) => ({
          tabId: d.id,
          tab: tabInfo(d),
          graph: g,
          rev: d.rev,
          effective: d.effective_params ?? {},
          inspect: d.inspect_node ?? null,
          status: 'idle',
          errors: [],
          selection: s.tabId === d.id ? s.selection.filter((id) => g.nodes.some((n) => n.id === id)) : [],
        }))
      },
      close() {
        clearTimeout(timer)
        generation++
        live.clear()
        liveLatest.clear()
        set({ tabId: null, tab: null, graph: EMPTY_GRAPH, rev: 0, effective: {}, inspect: null, selection: [], status: 'idle', errors: [] })
      },
      select(ids) {
        const cur = get().selection
        if (ids.length === cur.length && ids.every((v, i) => v === cur[i])) return
        set({ selection: ids })
      },
      dismissErrors: () => set({ errors: [] }),

      edit(fn, kind = 'struct') {
        const g = get().graph
        const next = fn(g)
        if (next === g) return
        set({ graph: next })
        markEdited(kind)
      },
      move(to) {
        get().edit((g) => moveNodes(g, to), 'pos')
      },
      addNode(info, pos) {
        const g = get().graph
        const r = addNode(g, info, nextFreePos(g, pos))
        get().edit(() => r.graph)
        set({ selection: [r.id] })
        return r.id
      },
      removeSelection() {
        const ids = new Set(get().selection)
        if (!ids.size) return
        get().edit((g) => removeNodes(g, ids))
        const insp = get().inspect
        set({ selection: [], inspect: insp != null && ids.has(insp) ? null : insp })
      },
      removeLinks(ids) {
        get().edit((g) => removeLinks(g, new Set(ids)))
      },
      connect(srcNode, srcPin, dstNode, dstPin) {
        const g = get().graph
        const next = connect(g, srcNode, srcPin, dstNode, dstPin)
        if (!next) return false
        get().edit(() => next)
        return true
      },
      duplicateSelection() {
        const ids = new Set(get().selection)
        if (!ids.size) return
        const r = duplicateNodes(get().graph, ids)
        get().edit(() => r.graph)
        set({ selection: r.ids })
      },
      toggleBypass() {
        const ids = new Set(get().selection)
        if (ids.size) get().edit((g) => setBypass(g, ids))
      },

      paramLive(node, key, value) {
        const id = `${node}:${key}`
        live.set(id, Math.max(Date.now(), (live.get(id) ?? 0) + 1)) // a commit still in flight must not close this drag
        set((s) => ({ graph: setParam(s.graph, node, key, value) }))
        clearOverride(node, key)
        const tab = get().tabId
        if (!tab) return
        liveLatest.set(id, { node, key, value })
        if (!liveScheduled) {
          liveScheduled = true
          raf(sendLive)
        }
      },
      paramCommit(node, key, value) {
        const tab = get().tabId
        if (!tab) return
        const id = `${node}:${key}`
        const startedAt = Math.max(Date.now(), (live.get(id) ?? 0) + 1) // unique per commit, even within one millisecond
        live.set(id, startedAt)
        liveLatest.delete(id)
        const gen = generation
        set((s) => ({ graph: setParam(s.graph, node, key, value) }))
        clearOverride(node, key)
        void enqueue(() => commitParam(tab, node, key, value, id, gen, startedAt))
      },
      paramSet(node, key, value) {
        get().paramCommit(node, key, value)
      },

      setInspect(node) {
        void meta(node == null ? { clear_inspect: true } : { inspect_node: node }, () => set({ inspect: node }))
      },
      setSource: (source) => meta({ source }),
      rename: (name) => meta({ name }),

      async flush() {
        clearTimeout(timer)
        await enqueue(commit)
      },
    }
  })

  return useEditor
}
