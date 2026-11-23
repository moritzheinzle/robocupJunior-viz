import type { AlignedData } from 'uplot'
import type { CompareResult, ConfigDiffEntry } from './model'

export type MetricRow = Record<string, unknown>

export const DEFAULT_EVENT = 'default'
const X_KEYS = ['epoch', 'generation', 'step'] as const

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

export const eventOf = (r: MetricRow): string => (typeof r.event === 'string' && r.event ? r.event : DEFAULT_EVENT)

/**
 * Fold new metric rows into the known ones. The REST backlog and the `run.metrics:<id>` pushes overlap, so identical
 * rows collapse; when every row has a timestamp `t` the result is ordered by it (pushes can arrive before the backlog).
 */
export function mergeRows(prev: MetricRow[], incoming: MetricRow[]): MetricRow[] {
  const seen = new Set(prev.map((r) => JSON.stringify(r)))
  const out = [...prev]
  for (const r of incoming) {
    const k = JSON.stringify(r)
    if (!seen.has(k)) {
      seen.add(k)
      out.push(r)
    }
  }
  if (out.every((r) => isNum(r.t))) out.sort((a, b) => (a.t as number) - (b.t as number))
  return out
}

export function eventCounts(rows: MetricRow[]): Record<string, number> {
  const c: Record<string, number> = {}
  for (const r of rows) c[eventOf(r)] = (c[eventOf(r)] ?? 0) + 1
  return c
}

/** The event to show first: `epoch` for trainings, else the one with the most rows. */
export function defaultEvent(counts: Record<string, number>): string {
  const names = Object.keys(counts)
  if (!names.length) return DEFAULT_EVENT
  if (counts.epoch) return 'epoch'
  return names.sort((a, b) => counts[b] - counts[a])[0]
}

export function pickXKey(rows: MetricRow[]): string {
  return X_KEYS.find((k) => rows.some((r) => isNum(r[k]))) ?? 'index'
}

// -- chart specs for one run ---------------------------------------------------------------------------------------

export interface ChartSpec {
  id: string
  title: string
  /** Series labels, one per y column of `data`. */
  labels: string[]
  data: AlignedData
  /** Rows before decimation; `data[0].length` is what is drawn. */
  total: number
}

/** "train_loss" and "val_loss" share the group "loss"; anything else is its own group. */
export function groupOf(key: string): { group: string; member: string } {
  const m = /^(train|val|valid|test|eval)_(.+)$/.exec(key)
  return m ? { group: m[2], member: m[1] } : { group: key, member: key }
}

/**
 * Keep at most `max` points but never lose a spike: the range is cut into buckets and each bucket keeps its first,
 * last and, per series, its minimum and maximum. Returns the kept indices, ascending.
 */
export function decimateIndices(n: number, ys: (number | null)[][], max: number): number[] {
  if (n <= max) return Array.from({ length: n }, (_, i) => i)
  const buckets = Math.max(1, Math.floor(max / (2 + 2 * Math.max(1, ys.length))))
  const size = n / buckets
  const keep = new Set<number>([0, n - 1])
  for (let b = 0; b < buckets; b++) {
    const lo = Math.floor(b * size)
    const hi = Math.min(n, Math.floor((b + 1) * size))
    keep.add(lo)
    keep.add(hi - 1)
    for (const y of ys) {
      let mn = -1
      let mx = -1
      for (let i = lo; i < hi; i++) {
        const v = y[i]
        if (v == null) continue
        if (mn < 0 || v < (y[mn] as number)) mn = i
        if (mx < 0 || v > (y[mx] as number)) mx = i
      }
      if (mn >= 0) keep.add(mn)
      if (mx >= 0) keep.add(mx)
    }
  }
  return [...keep].sort((a, b) => a - b)
}

export interface RunCharts {
  xKey: string
  charts: ChartSpec[]
  decimated: boolean
}

/** Metric rows of one event to charts: one per metric, with train_/val_ pairs overlaid. Rows without a numeric x are skipped; a repeated x keeps the last row. */
export function buildCharts(rows: MetricRow[], event: string, xKey?: string, maxPoints = 2000): RunCharts {
  const sel = rows.filter((r) => eventOf(r) === event)
  const x = xKey || pickXKey(sel)
  const byX = new Map<number, MetricRow>()
  sel.forEach((r, i) => {
    const xv = x === 'index' ? i : r[x]
    if (isNum(xv)) byX.set(xv, r)
  })
  const xs = [...byX.keys()].sort((a, b) => a - b)
  const keys = [...new Set(sel.flatMap((r) => Object.keys(r).filter((k) => k !== 't' && k !== 'event' && k !== 'epochs' && k !== x && sel.some((q) => isNum(q[k])))))].filter((k) => xs.some((xv) => isNum(byX.get(xv)![k])))
  const groups = new Map<string, string[]>()
  for (const k of keys) {
    const { group } = groupOf(k)
    groups.set(group, [...(groups.get(group) ?? []), k])
  }
  let decimated = false
  const charts: ChartSpec[] = [...groups.entries()].map(([group, members]) => {
    const cols = members.map((k) => xs.map((xv) => (isNum(byX.get(xv)![k]) ? (byX.get(xv)![k] as number) : null)))
    const idx = decimateIndices(xs.length, cols, maxPoints)
    if (idx.length < xs.length) decimated = true
    return {
      id: group,
      title: group,
      labels: members.map((k) => (members.length > 1 ? groupOf(k).member : k)),
      data: [idx.map((i) => xs[i]), ...cols.map((c) => idx.map((i) => c[i]))] as AlignedData,
      total: xs.length,
    }
  })
  return { xKey: x, charts, decimated }
}

// -- compare -----------------------------------------------------------------------------------------------------

export interface RunStyle {
  /** CSS custom property of the stroke. Distinction is by tone, dash, width and marker, never hue. */
  tone: '--text' | '--text-muted'
  dash: number[]
  width: number
  marker: 'circle' | 'square' | 'triangle' | 'diamond'
  /** Hollow markers are drawn in the background colour. */
  hollow: boolean
}

/** Up to four runs, distinguishable in both themes without colour. */
export const RUN_STYLES: RunStyle[] = [
  { tone: '--text', dash: [], width: 2.4, marker: 'circle', hollow: false },
  { tone: '--text-muted', dash: [8, 5], width: 1.8, marker: 'square', hollow: true },
  { tone: '--text', dash: [2, 3], width: 1.8, marker: 'triangle', hollow: false },
  { tone: '--text-muted', dash: [10, 3, 2, 3], width: 1.2, marker: 'diamond', hollow: true },
]

export const styleSignature = (s: RunStyle): string => `${s.tone}|${s.dash.join(',')}|${s.width}|${s.marker}|${s.hollow}`

export interface CompareChart {
  key: string
  data: AlignedData
  /** Per run id: does it have any value for this metric? */
  has: boolean[]
}

export interface CompareCharts {
  xLabel: string
  charts: CompareChart[]
  /** Runs (ids) that have no rows for the chosen event. */
  missingEvent: string[]
}

/**
 * Map the server's aligned series to uPlot data in `ids` order. `null` stays null (a gap, not a zero). Time `t` is shown
 * relative to its first point because epoch seconds are unreadable on an axis.
 */
export function compareCharts(res: CompareResult, ids: string[]): CompareCharts {
  const m = res.metrics
  const t0 = m.x_key === 't' && m.x.length ? m.x[0] : 0
  const x = t0 ? m.x.map((v) => v - t0) : m.x
  const charts = Object.keys(m.series)
    .filter((k) => k !== 'epochs') // the planned epoch count, constant
    .sort()
    .map((key): CompareChart => {
      const per = m.series[key]
      const cols = ids.map((id) => per[id] ?? x.map(() => null))
      return { key, data: [x, ...cols] as AlignedData, has: cols.map((c) => c.some((v) => v != null)) }
    })
  const missingEvent = ids.filter((id) => !(m.events[id]?.[m.event] > 0))
  return { xLabel: m.x_key === 't' ? 't (s)' : m.x_key, charts, missingEvent }
}

// -- config diff -------------------------------------------------------------------------------------------------

/** "Only differences" hides equal rows; the text filter matches the path or any shown value. */
export function filterDiff(entries: ConfigDiffEntry[], onlyDiff: boolean, q: string): ConfigDiffEntry[] {
  const needle = q.trim().toLowerCase()
  return entries.filter((e) => {
    if (onlyDiff && e.equal) return false
    if (!needle) return true
    return e.path.toLowerCase().includes(needle) || Object.values(e.values).some((v) => JSON.stringify(v ?? '').toLowerCase().includes(needle))
  })
}

/** Distinct run kinds among the compared runs (more than one means a mixed compare). */
export const kindsOf = (runs: { kind: string }[]): string[] => [...new Set(runs.map((r) => r.kind))]
