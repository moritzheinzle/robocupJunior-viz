/** Pure mapping from an eval run's files (metrics rows, per-combo result.json) to what the drawer shows. */

export interface ComboRow {
  slug: string
  combo: string
  f1: number
  precision: number
  recall: number
  tp: number
  fp: number
  fn: number
  expected: number
  mapPct: number
  wallAccuracyPct: number
  visionMs: number
  /** Robot target speed, m/s. */
  speed: number
  /** Sim time / wall time. */
  speedup: number
  replayFrames: number
}

export type VictimStatus = 'MATCH' | 'WRONG_TYPE' | 'MISSED' | 'FALSE_POS'

export interface VictimEntry {
  index: number
  expected: string
  detected: string
  status: VictimStatus | string
  conf: number
  simTimeS: number
  pose: { x: number; y: number; z: number; yaw: number } | null
  snapshot: string | null
  annotated: string | null
}

const num = (v: unknown, d = 0): number => (typeof v === 'number' && Number.isFinite(v) ? v : d)
const str = (v: unknown, d = ''): string => (typeof v === 'string' ? v : d)

/** The `combo` metric rows of an eval run (anything else in metrics.jsonl is ignored). Newest result of a combo wins. */
export function rowsFromMetrics(metrics: readonly Record<string, unknown>[]): ComboRow[] {
  const bySlug = new Map<string, ComboRow>()
  for (const m of metrics) {
    if (m.event !== 'combo') continue
    const combo = str(m.combo)
    const slug = str(m.slug, combo)
    if (!slug) continue
    bySlug.set(slug, {
      slug,
      combo,
      f1: num(m.f1),
      precision: num(m.precision),
      recall: num(m.recall),
      tp: num(m.tp),
      fp: num(m.fp),
      fn: num(m.fn),
      expected: num(m.expected),
      mapPct: num(m.map_pct),
      wallAccuracyPct: num(m.wall_accuracy_pct),
      visionMs: num(m.vision_ms),
      speed: num(m.speed),
      speedup: num(m.speedup),
      replayFrames: num(m.replay_frames),
    })
  }
  return [...bySlug.values()].sort((a, b) => b.f1 - a.f1 || b.mapPct - a.mapPct || a.visionMs - b.visionMs)
}

/** Victim list of a `combos/<slug>/result.json` artifact; tolerates missing fields. */
export function victimsFromResult(result: unknown): VictimEntry[] {
  const list = (result as { victims?: unknown } | null)?.victims
  if (!Array.isArray(list)) return []
  return list.map((raw, i) => {
    const v = (raw ?? {}) as Record<string, unknown>
    const p = v.pose as Record<string, unknown> | null | undefined
    return {
      index: num(v.index, i),
      expected: str(v.expected),
      detected: str(v.detected),
      status: str(v.status, 'MISSED'),
      conf: num(v.conf),
      simTimeS: num(v.sim_time_s),
      pose: p && typeof p === 'object' ? { x: num(p.x), y: num(p.y), z: num(p.z), yaw: num(p.yaw) } : null,
      snapshot: typeof v.snapshot === 'string' ? v.snapshot : null,
      annotated: typeof v.annotated === 'string' ? v.annotated : null,
    }
  })
}

const STATUS_LABEL: Record<string, string> = {
  MATCH: 'Match',
  WRONG_TYPE: 'Wrong type',
  MISSED: 'Missed',
  FALSE_POS: 'False positive',
}

export const statusLabel = (status: string): string => STATUS_LABEL[status] ?? status

/** Neutral for everything the robot got right or at least saw, danger only for victims it missed. */
export function statusVariant(status: string): 'neutral' | 'outline' | 'danger' {
  if (status === 'MISSED') return 'danger'
  if (status === 'MATCH') return 'neutral'
  return 'outline'
}

export const artifactUrl = (runId: string, path: string): string =>
  `/api/runs/${encodeURIComponent(runId)}/artifacts/${path.split('/').map(encodeURIComponent).join('/')}`

export const pct = (v: number): string => `${v.toFixed(v >= 99.95 || v === 0 ? 0 : 1)}%`
