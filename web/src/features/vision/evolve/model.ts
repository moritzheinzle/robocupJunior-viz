/** Pure logic of the Evolve tool: payload types, detail reconciliation, series for the charts, candidate lists. */
import type uPlot from 'uplot'
import type { components } from '../../../api/client'

type S = components['schemas']
export type EvolveDetail = S['EvolveDetail']
export type CandidateDto = S['CandidateDto']
export type GenerationDto = S['GenerationDto']
export type EvolveState = S['EvolveDetail']['state']
export type BenchmarkInfo = S['BenchmarkInfo']
export type BenchmarkRequest = S['BenchmarkRequest']
export type BenchmarkMode = BenchmarkRequest['mode']
export type EvolveConfig = S['EvolveConfigDto']
export type EvolveSessionSummary = S['EvolveSessionSummary']
/** Per-frame meta of `evolve.preview:<job>` (stream metas are not part of the OpenAPI document). */
export interface EvolvePreviewMeta {
  job_id: string
  cand: number
  sample: number
  n_samples: number
  generation: number
  label: string
  holdout: boolean
  gt_bbox: number[] | null
  sample_meta: string
  info: string
  w: number
  h: number
}

const TERMINAL: ReadonlySet<string> = new Set(['finished', 'stopped', 'cancelled', 'failed'])
export const isTerminal = (state: string): boolean => TERMINAL.has(state)

export const STATE_LABEL: Record<string, string> = {
  starting: 'Starting',
  running: 'Running',
  paused: 'Paused',
  stopping: 'Stopping',
  finished: 'Finished',
  stopped: 'Stopped',
  cancelled: 'Cancelled',
  failed: 'Failed',
  pausing: 'Pausing',
  resuming: 'Resuming',
}

// -- detail reconciliation ---------------------------------------------------------------------------------------

export function asDetail(v: unknown): EvolveDetail | null {
  if (!v || typeof v !== 'object') return null
  const o = v as Partial<EvolveDetail>
  if (typeof o.job_id !== 'string' || typeof o.state !== 'string' || !Array.isArray(o.history) || !Array.isArray(o.pareto)) return null
  return v as EvolveDetail
}

/**
 * Should `next` replace `cur`? Pushes (topic) and answers (REST) of one job race each other, so a late older answer must
 * not roll the screen back. Elapsed time orders them (it is frozen once the job ended); ties go to the newcomer because a
 * state change can happen between two ticks.
 */
export function isNewer(cur: EvolveDetail | null, next: EvolveDetail): boolean {
  if (!cur || cur.job_id !== next.job_id) return true
  if (isTerminal(cur.state) && !isTerminal(next.state)) return false
  if (!isTerminal(cur.state) && isTerminal(next.state)) return true
  if (next.elapsed_s !== cur.elapsed_s) return next.elapsed_s > cur.elapsed_s
  if (next.history.length !== cur.history.length) return next.history.length > cur.history.length
  return next.evals_total >= cur.evals_total
}

const same = (a: unknown, b: unknown): boolean => a === b || JSON.stringify(a) === JSON.stringify(b)

function keepList<T extends { id: number }>(prev: readonly T[], next: readonly T[]): readonly T[] {
  const byId = new Map(prev.map((c) => [c.id, c]))
  let identical = prev.length === next.length
  const out = next.map((c, i) => {
    const old = byId.get(c.id)
    const keep = old && same(old, c) ? old : c
    if (identical && prev[i] !== keep) identical = false
    return keep
  })
  return identical ? prev : out
}

/**
 * Give `next` the identities of everything that did not change, so memoised charts, tables and scatter plots only redo
 * work for the parts that moved (the payload is a fresh JSON tree every tick).
 */
export function reconcileDetail(prev: EvolveDetail | null, next: EvolveDetail): EvolveDetail {
  if (!prev || prev.job_id !== next.job_id) return next
  const history =
    prev.history.length === next.history.length && same(prev.history[prev.history.length - 1], next.history[next.history.length - 1]) ? prev.history : next.history
  const champion = prev.champion && next.champion && same(prev.champion, next.champion) ? prev.champion : next.champion
  return {
    ...next,
    history,
    champion,
    pareto: keepList(prev.pareto, next.pareto) as CandidateDto[],
    population: keepList(prev.population, next.population) as CandidateDto[],
  }
}

/** Fraction 0..1 of the whole run (finished generations plus the running one's evaluated share). */
export function progressFraction(d: EvolveDetail): number {
  const max = Math.max(1, d.max_generations)
  const inGen = d.gen_size > 0 ? Math.min(1, d.gen_done / d.gen_size) : 0
  return Math.min(1, (d.generation + inGen) / max)
}

/** The user's last pause/resume request: the server only reaches `paused` once in-flight candidates finish. */
export type Intent = 'pause' | 'resume' | null

/** The state to show: the server's, or a pending one while a requested pause/resume has not happened yet. */
export function viewState(state: string, intent: Intent): string {
  if (intent === 'pause' && state === 'running') return 'pausing'
  if (intent === 'resume' && state === 'paused') return 'resuming'
  return state
}

/** Intent still meaningful for this state (it is dropped once the server got there, or the job ended). */
export function settleIntent(intent: Intent, state: string): Intent {
  if (intent === 'pause' && state !== 'running') return null
  if (intent === 'resume' && state !== 'paused') return null
  return intent
}

// -- charts ------------------------------------------------------------------------------------------------------

export interface Curves {
  /** x = generation. */
  fitness: uPlot.AlignedData
  quality: uPlot.AlignedData
  generations: number
}

export function curvesOf(history: readonly GenerationDto[]): Curves {
  const x = history.map((g) => g.generation)
  return {
    fitness: [x, history.map((g) => g.best_fitness), history.map((g) => g.mean_fitness)],
    quality: [x, history.map((g) => g.best_f1), history.map((g) => g.best_val_f1), history.map((g) => g.best_iou)],
    generations: history.length,
  }
}

// -- candidates --------------------------------------------------------------------------------------------------

export type Kind = 'champion' | 'pareto' | 'population'

export interface Point {
  id: number
  x: number
  y: number
  kind: Kind
  nodes: number
  generation: number
}

/** One point per candidate (champion over Pareto over population), x = latency in ms, y = quality. */
export function scatterPoints(d: Pick<EvolveDetail, 'pareto' | 'population' | 'champion'> | null): Point[] {
  if (!d) return []
  const seen = new Map<number, Point>()
  const add = (c: CandidateDto, kind: Kind) => {
    const old = seen.get(c.id)
    const rank = (k: Kind) => (k === 'champion' ? 2 : k === 'pareto' ? 1 : 0)
    if (old && rank(old.kind) >= rank(kind)) return
    seen.set(c.id, { id: c.id, x: c.metrics.avg_ms, y: c.quality, kind, nodes: c.metrics.active_nodes, generation: c.generation })
  }
  for (const c of d.population) add(c, 'population')
  for (const c of d.pareto) add(c, 'pareto')
  if (d.champion) add(d.champion, 'champion')
  return [...seen.values()]
}

export type ListView = 'pareto' | 'population'

/** Rows of the candidate table. Order is by quality, then id, so it only changes when the numbers do. */
export function candidateRows(d: Pick<EvolveDetail, 'pareto' | 'population'> | null, view: ListView): CandidateDto[] {
  if (!d) return []
  const src = view === 'pareto' ? d.pareto : d.population
  return [...src].sort((a, b) => b.quality - a.quality || a.id - b.id)
}

type Lists = Pick<EvolveDetail, 'pareto' | 'population' | 'champion'>

export function findCandidate(d: Lists | null, id: number | null): CandidateDto | null {
  if (!d) return null
  if (id == null) return d.champion
  if (d.champion?.id === id) return d.champion
  return d.pareto.find((c) => c.id === id) ?? d.population.find((c) => c.id === id) ?? null
}

export interface Selection {
  /** `null` follows the champion. */
  id: number | null
  /** The candidate the selection points at, if it is in the current lists. */
  candidate: CandidateDto | null
  /** A pinned candidate that left the lists (a newer generation replaced it); it can still be there server-side. */
  stale: boolean
}

/**
 * Selection is by candidate id and only changes when the user picks something: a new generation neither moves it nor
 * resets it. A pinned id that dropped out of the lists is reported as `stale`, not silently replaced.
 */
export function resolveSelection(d: Lists | null, id: number | null): Selection {
  const candidate = findCandidate(d, id)
  return { id, candidate, stale: id != null && d != null && candidate == null }
}

/** The id to pass to the REST routes: a candidate id or the literal `champion`. */
export const candidateKey = (id: number | null): string => (id == null ? 'champion' : String(id))

/** Next/previous id in a list for j/k navigation; clamps, starts from the first/last when nothing is selected. */
export function stepCandidate(rows: readonly CandidateDto[], current: number | null, champion: number | null, delta: 1 | -1): number | null {
  if (rows.length === 0) return current
  const at = rows.findIndex((c) => c.id === (current ?? champion))
  const i = at < 0 ? (delta > 0 ? 0 : rows.length - 1) : Math.min(rows.length - 1, Math.max(0, at + delta))
  return rows[i].id
}

// -- config ------------------------------------------------------------------------------------------------------

export const DEFAULT_CONFIG: EvolveConfig = {
  backend: 'cgp_nsga2',
  target_mode: 'roi_finder',
  population_size: 20,
  max_generations: 40,
  num_nodes: 12,
  elite_count: 3,
  mutation_rate: 0.22,
  crossover_rate: 0.55,
  latency_weight: 0.015,
  complexity_weight: 0.008,
  fp_penalty_weight: 0.08,
  iou_threshold: 0.35,
  workers: 2,
  seed: 42,
  classifier_op: 'onnx_classifier',
  onnx_path: 'models/smiley_32x32.onnx',
}

export const DEFAULT_BENCHMARK: BenchmarkRequest = { mode: 'synthetic', num_samples: 24, holdout_frac: 0.2, seed: 42, maze_sim_s: 25, force: false }

/** Client-side check of the one cross-field rule; the server enforces all bounds with a 422. */
export function configProblem(c: EvolveConfig): string | null {
  if (c.elite_count > c.population_size) return 'Elite count must not exceed the population size'
  return null
}

/** Merge a stored config over the defaults, keeping only known keys with matching types. */
export function sanitizeConfig(raw: unknown): EvolveConfig {
  const out = { ...DEFAULT_CONFIG } as Record<string, unknown>
  if (raw && typeof raw === 'object') {
    for (const [k, def] of Object.entries(DEFAULT_CONFIG)) {
      const v = (raw as Record<string, unknown>)[k]
      if (typeof v === typeof def) out[k] = v
    }
  }
  return out as unknown as EvolveConfig
}

// -- candidate actions -------------------------------------------------------------------------------------------

/** Human text for a failed to-vision call. 409 means different things for the two modes. */
export function toVisionProblem(mode: 'new_tab' | 'replace', status: number, messages: readonly string[]): { text: string; kind: 'limit' | 'stale' | 'gone' | 'other' } {
  const first = messages[0] ?? `request failed (${status})`
  if (status === 404) return { kind: 'gone', text: 'The candidate or the target tab no longer exists.' }
  if (status === 409 && mode === 'new_tab') return { kind: 'limit', text: first }
  if (status === 409) return { kind: 'stale', text: 'The target tab changed since you last looked at it. Nothing was overwritten.' }
  return { kind: 'other', text: first }
}

export function formatMs(ms: number): string {
  return ms < 10 ? ms.toFixed(2) : ms < 100 ? ms.toFixed(1) : ms.toFixed(0)
}
