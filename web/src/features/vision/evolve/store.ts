import { create } from 'zustand'
import {
  asDetail,
  DEFAULT_BENCHMARK,
  DEFAULT_CONFIG,
  isNewer,
  isTerminal,
  reconcileDetail,
  sanitizeConfig,
  settleIntent,
  type BenchmarkRequest,
  type EvolveConfig,
  type EvolveDetail,
  type Intent,
  type ListView,
} from './model'

const SETUP_KEY = 'rcj.evolve.setup'
const VIEW_KEY = 'rcj.evolve.open'

function readJson(key: string): unknown {
  try {
    return JSON.parse(localStorage.getItem(key) ?? 'null')
  } catch {
    return null
  }
}

function writeJson(key: string, v: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(v))
  } catch {
    /* private window or blocked storage: the setup just is not remembered */
  }
}

/** Evolve view open (instead of the node graph). Remembered per browser. */
export const useEvolveUi = create<{ open: boolean; setOpen: (o: boolean) => void; toggle: () => void }>((set, get) => ({
  open: readJson(VIEW_KEY) === true,
  setOpen(open) {
    writeJson(VIEW_KEY, open)
    set({ open })
  },
  toggle: () => get().setOpen(!get().open),
}))

/** Minimum gap between two applied live updates; a burst collapses into one render (the payload carries ~100 candidates). */
export const DETAIL_THROTTLE_MS = 250

interface EvolveStore {
  jobId: string | null
  detail: EvolveDetail | null
  intent: Intent
  /** Pinned candidate id; `null` follows the champion. Only the user changes it. */
  selected: number | null
  sample: number
  listView: ListView
  benchmarkId: string | null
  /** A server-reported problem with the followed job (it vanished). */
  lost: boolean
  /** Tab whose graph seeds the next evolution (null = random start). */
  seedTab: string | null
  config: EvolveConfig
  benchmark: BenchmarkRequest
  follow(jobId: string | null): void
  setIntent(i: Intent): void
  select(id: number | null): void
  setSample(n: number): void
  setListView(v: ListView): void
  setBenchmarkId(id: string | null): void
  setSeedTab(id: string | null): void
  setConfig(c: Partial<EvolveConfig>): void
  setBenchmark(b: Partial<BenchmarkRequest>): void
  markLost(): void
}

const stored = readJson(SETUP_KEY) as { config?: unknown; benchmark?: Partial<BenchmarkRequest>; benchmarkId?: unknown } | null

export const useEvolve = create<EvolveStore>((set, get) => ({
  jobId: null,
  detail: null,
  intent: null,
  selected: null,
  sample: 0,
  listView: 'pareto',
  benchmarkId: typeof stored?.benchmarkId === 'string' ? stored.benchmarkId : null,
  lost: false,
  seedTab: null,
  config: stored ? sanitizeConfig(stored.config) : { ...DEFAULT_CONFIG },
  benchmark: { ...DEFAULT_BENCHMARK, ...stored?.benchmark, force: false },
  follow(jobId) {
    if (jobId === get().jobId) return
    flushTimer()
    pending = null
    set({ jobId, detail: null, intent: null, selected: null, sample: 0, lost: false })
  },
  setIntent: (intent) => set({ intent }),
  select: (selected) => set({ selected }),
  setSample: (sample) => set({ sample }),
  setListView: (listView) => set({ listView }),
  setBenchmarkId(benchmarkId) {
    set({ benchmarkId })
    persist()
  },
  setSeedTab: (seedTab) => set({ seedTab }),
  setConfig(c) {
    set((s) => ({ config: { ...s.config, ...c } }))
    persist()
  },
  setBenchmark(b) {
    set((s) => ({ benchmark: { ...s.benchmark, ...b } }))
    persist()
  },
  markLost: () => set({ lost: true }),
}))

function persist(): void {
  const { config, benchmark, benchmarkId } = useEvolve.getState()
  writeJson(SETUP_KEY, { config, benchmark: { ...benchmark, force: false }, benchmarkId })
}

// -- live feed -----------------------------------------------------------------------------------------------------

let pending: EvolveDetail | null = null
let timer: ReturnType<typeof setTimeout> | undefined
let lastApplied = 0

function flushTimer(): void {
  clearTimeout(timer)
  timer = undefined
}

function apply(next: EvolveDetail): void {
  lastApplied = Date.now()
  useEvolve.setState((s) => {
    const base = s.jobId === next.job_id ? s.detail : null
    if (!isNewer(base, next)) return s
    return { detail: reconcileDetail(base, next), intent: settleIntent(s.intent, next.state), lost: false }
  })
}

/**
 * Feed a payload (topic push or REST answer) of the followed job. Updates are applied at most every
 * `DETAIL_THROTTLE_MS` (the newest one wins), except state changes and the end of the job, which show at once.
 */
export function ingest(raw: unknown): void {
  const d = asDetail(raw)
  const s = useEvolve.getState()
  if (!d || d.job_id !== s.jobId) return
  const cur = pending && isNewer(s.detail, pending) ? pending : s.detail
  if (!isNewer(cur, d)) return
  const urgent = !s.detail || s.detail.state !== d.state || isTerminal(d.state) || s.detail.history.length !== d.history.length
  const wait = lastApplied + DETAIL_THROTTLE_MS - Date.now()
  if (urgent || wait <= 0) {
    flushTimer()
    pending = null
    apply(d)
    return
  }
  pending = d
  if (timer === undefined)
    timer = setTimeout(() => {
      timer = undefined
      const p = pending
      pending = null
      if (p && useEvolve.getState().jobId === p.job_id) apply(p)
    }, wait)
}

/** Test helper: forget throttling state. */
export function resetFeed(): void {
  flushTimer()
  pending = null
  lastApplied = 0
}
