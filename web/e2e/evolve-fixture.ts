// Helpers for the Evolve e2e specs and shots: a small synthetic benchmark and short evolutions through the real API.
// Evolutions and benchmarks live in memory (and in the throwaway state/runs dirs of the test server); the only file the
// UI can write is a saved pipeline, which the specs remove again (see PIPELINE).
// Keep this file to erasable TypeScript syntax: Node runs it directly (type stripping).
import { rmSync } from 'node:fs'
import { join } from 'node:path'
import { repoRoot } from './server.ts'
import { waitJob } from './train-fixture.ts'

export const PIPELINE = 'e2e_e4_pipeline'

async function call<T>(base: string, method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${base}${path}`, { method, headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
  if (!res.ok) throw new Error(`${method} ${path} -> ${res.status} ${await res.text()}`)
  return (await res.json()) as T
}

export interface Detail {
  job_id: string
  state: string
  generation: number
  gen_done: number
  history: unknown[]
  champion: { id: number } | null
  pareto: { id: number }[]
  population: { id: number }[]
}

/** The benchmark every spec uses: small enough to build and evaluate in a blink. */
export async function buildBenchmark(base: string, samples = 120): Promise<string> {
  const r = await call<{ benchmark_id: string; job: { id: string } | null }>(base, 'POST', '/api/evolve/benchmarks', { mode: 'synthetic', num_samples: samples, holdout_frac: 0.25, seed: 7 })
  if (r.job) {
    const done = await waitJob(base, r.job.id, 60_000)
    if (done.state !== 'succeeded') throw new Error(`benchmark build ${done.state}: ${done.error}`)
  }
  return r.benchmark_id
}

/** Start an evolution (small population; `generations` decides how long it keeps running). Returns the job id. */
export async function startEvolution(base: string, benchmark: string, generations = 500, population = 24): Promise<string> {
  const job = await call<{ id: string }>(base, 'POST', '/api/evolve', {
    benchmark_id: benchmark,
    config: { population_size: population, max_generations: generations, num_nodes: 8, elite_count: 2, workers: 2, seed: 3 },
  })
  return job.id
}

export const detail = (base: string, job: string): Promise<Detail> => call<Detail>(base, 'GET', `/api/evolve/${job}`)

export async function waitDetail(base: string, job: string, pred: (d: Detail) => boolean, timeoutMs = 90_000): Promise<Detail> {
  const end = Date.now() + timeoutMs
  for (;;) {
    const d = await detail(base, job)
    if (pred(d)) return d
    if (Date.now() > end) throw new Error(`evolution ${job} did not reach the wanted state (now ${d.state}, generation ${d.generation})`)
    await new Promise((r) => setTimeout(r, 150))
  }
}

/** End any running evolution so the next spec has the single evolution slot to itself. */
export async function endEvolutions(base: string): Promise<void> {
  const list = await call<{ sessions: { job_id: string; state: string }[] }>(base, 'GET', '/api/evolve')
  for (const s of list.sessions) {
    if (['finished', 'stopped', 'cancelled', 'failed'].includes(s.state)) continue
    await fetch(`${base}/api/jobs/${s.job_id}/cancel`, { method: 'POST' })
    await waitDetail(base, s.job_id, (d) => ['finished', 'stopped', 'cancelled', 'failed'].includes(d.state), 30_000).catch(() => {})
  }
}

export function removePipeline(): void {
  rmSync(join(repoRoot, 'assets', 'vision_pipelines', `${PIPELINE}.json`), { force: true })
}
