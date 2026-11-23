import type { components } from '../../api/client'

export type BenchmarkResult = components['schemas']['BenchmarkResult']
export type Aggregate = components['schemas']['BenchmarkAggregate']
export type Cell = components['schemas']['BenchmarkCell']
export type Victim = components['schemas']['BenchmarkVictim']
export type Stat = components['schemas']['BenchmarkStat']

export const NA = 'n/a'

/** Cells (evaluations) of the selected matrix. */
export const cellCount = (pipelines: number, mazes: number, lighting: number): number => pipelines * mazes * lighting

/** Human message when the matrix is empty or above the server cap; null when it can run. */
export function matrixProblem(pipelines: number, mazes: number, lighting: number, maxCells: number): string | null {
  if (!pipelines || !mazes || !lighting) return 'Select at least one pipeline, one maze and one lighting preset.'
  const n = cellCount(pipelines, mazes, lighting)
  return n > maxCells ? `${n} cells exceed the limit of ${maxCells}. Select fewer pipelines, mazes or lighting presets.` : null
}

export const pct = (v: number | null | undefined): string => (v == null ? NA : `${(v * 100).toFixed(0)}%`)
export const seconds = (v: number | null | undefined): string => (v == null ? NA : `${v.toFixed(1)} s`)

/** `mean ± std`, or n/a without samples. */
export function meanStd(s: Stat, digits: number, scale = 1): string {
  if (s.mean == null) return NA
  const m = (s.mean * scale).toFixed(digits)
  return s.n > 1 && s.std != null ? `${m} ± ${(s.std * scale).toFixed(digits)}` : m
}

/** "3/5" with the never-found count made explicit. */
export function foundText(found: number, expected: number): string {
  if (!expected) return NA
  return `${found}/${expected}`
}

/** Mean time over found victims plus how many were never found (they are not averaged in). */
export function timeText(mean: number | null | undefined, neverFound: number): string {
  if (mean == null) return neverFound ? `none found (${neverFound} missed)` : NA
  return neverFound ? `${seconds(mean)} (${neverFound} missed)` : seconds(mean)
}

export const cellsOf = (r: BenchmarkResult, pipeline: string): Cell[] => r.cells.filter((c) => c.pipeline === pipeline)

export type JobPhase = 'idle' | 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'
