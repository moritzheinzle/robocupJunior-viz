import { describe, expect, it } from 'vitest'
import {
  asDetail,
  candidateKey,
  candidateRows,
  configProblem,
  curvesOf,
  DEFAULT_CONFIG,
  findCandidate,
  isNewer,
  progressFraction,
  reconcileDetail,
  resolveSelection,
  sanitizeConfig,
  scatterPoints,
  settleIntent,
  stepCandidate,
  toVisionProblem,
  viewState,
  type CandidateDto,
  type EvolveDetail,
} from './model'

const cand = (id: number, quality: number, ms = 1, gen = 1): CandidateDto => ({
  id,
  generation: gen,
  quality,
  ops: ['a'],
  metrics: { fitness: quality, train_f1: quality, val_f1: quality, mean_iou: 0.5, precision: 1, recall: 1, avg_fp_per_frame: 0, avg_ms: ms, active_nodes: 4 },
})

const gen = (g: number) => ({ generation: g, best_fitness: g, mean_fitness: g / 2, best_f1: 0.5, mean_f1: 0.3, best_val_f1: 0.4, best_iou: 0.6, best_ms: 1, best_nodes: 4, mutation_rate: 0.2, pareto_size: 2, elapsed_s: g })

const detail = (over: Partial<EvolveDetail> = {}): EvolveDetail => ({
  job_id: 'j1',
  state: 'running',
  backend: 'cgp_nsga2',
  target_mode: 'roi_finder',
  benchmark_id: 'b',
  n_samples: 10,
  seed: 1,
  generation: 2,
  max_generations: 10,
  gen_size: 8,
  gen_done: 4,
  evals_total: 20,
  evals_per_sec: 2,
  elapsed_s: 10,
  status_text: '',
  partial: false,
  history: [gen(1), gen(2)],
  champion: cand(3, 0.9, 2),
  pareto: [cand(3, 0.9, 2), cand(5, 0.7, 1)],
  population: [cand(3, 0.9, 2), cand(5, 0.7, 1), cand(7, 0.4, 3), cand(8, 0.6, 0.5)],
  ...over,
})

describe('asDetail', () => {
  it('accepts a detail and rejects junk', () => {
    expect(asDetail(detail())).not.toBeNull()
    expect(asDetail(null)).toBeNull()
    expect(asDetail({ job_id: 'x' })).toBeNull()
    expect(asDetail({ job_id: 'x', state: 'running', history: 1, pareto: [] })).toBeNull()
  })
})

describe('isNewer', () => {
  it('orders by elapsed time so a late older answer does not roll back', () => {
    const cur = detail({ elapsed_s: 12 })
    expect(isNewer(cur, detail({ elapsed_s: 10 }))).toBe(false)
    expect(isNewer(cur, detail({ elapsed_s: 13 }))).toBe(true)
  })
  it('lets a tie through (a state change between ticks) and never un-ends a job', () => {
    expect(isNewer(detail(), detail({ state: 'paused' }))).toBe(true)
    expect(isNewer(detail({ state: 'stopped' }), detail({ state: 'running', elapsed_s: 99 }))).toBe(false)
    expect(isNewer(detail({ state: 'running', elapsed_s: 99 }), detail({ state: 'stopped', elapsed_s: 5 }))).toBe(true)
  })
  it('takes anything for another job', () => {
    expect(isNewer(detail({ elapsed_s: 99 }), detail({ job_id: 'j2', elapsed_s: 1 }))).toBe(true)
    expect(isNewer(null, detail())).toBe(true)
  })
})

describe('reconcileDetail', () => {
  it('keeps the identity of unchanged candidates, champion and history', () => {
    const a = detail()
    const b = reconcileDetail(a, JSON.parse(JSON.stringify({ ...a, gen_done: 6, elapsed_s: 11 })))
    expect(b.gen_done).toBe(6)
    expect(b.history).toBe(a.history)
    expect(b.champion).toBe(a.champion)
    expect(b.pareto).toBe(a.pareto)
    expect(b.population).toBe(a.population)
  })
  it('replaces only what changed', () => {
    const a = detail()
    const next = JSON.parse(JSON.stringify(a)) as EvolveDetail
    next.population[3] = cand(8, 0.65, 0.5)
    next.history.push(gen(3))
    const b = reconcileDetail(a, next)
    expect(b.pareto).toBe(a.pareto)
    expect(b.population).not.toBe(a.population)
    expect(b.population[0]).toBe(a.population[0])
    expect(b.population[3]).not.toBe(a.population[3])
    expect(b.history).not.toBe(a.history)
  })
  it('does not share anything across jobs', () => {
    const a = detail()
    const n = detail({ job_id: 'j2' })
    expect(reconcileDetail(a, n)).toBe(n)
  })
})

describe('progress and pending states', () => {
  it('counts the running generation', () => {
    expect(progressFraction(detail())).toBeCloseTo((2 + 0.5) / 10)
    expect(progressFraction(detail({ generation: 10, gen_size: 0, gen_done: 0 }))).toBe(1)
  })
  it('shows pausing until the server reports paused, resuming until it runs again', () => {
    expect(viewState('running', 'pause')).toBe('pausing')
    expect(viewState('paused', 'pause')).toBe('paused')
    expect(viewState('paused', 'resume')).toBe('resuming')
    expect(viewState('running', 'resume')).toBe('running')
    expect(viewState('running', null)).toBe('running')
  })
  it('drops the intent once reached or the job ended', () => {
    expect(settleIntent('pause', 'running')).toBe('pause')
    expect(settleIntent('pause', 'paused')).toBeNull()
    expect(settleIntent('pause', 'stopped')).toBeNull()
    expect(settleIntent('resume', 'paused')).toBe('resume')
    expect(settleIntent('resume', 'running')).toBeNull()
  })
})

describe('curvesOf', () => {
  it('maps the history to aligned series by generation', () => {
    const c = curvesOf([gen(1), gen(2), gen(3)])
    expect(c.fitness[0]).toEqual([1, 2, 3])
    expect(c.fitness[1]).toEqual([1, 2, 3])
    expect(c.fitness[2]).toEqual([0.5, 1, 1.5])
    expect(c.quality).toHaveLength(4)
    expect(c.generations).toBe(3)
    expect(curvesOf([]).fitness[0]).toEqual([])
  })
})

describe('scatterPoints', () => {
  it('gives each candidate one point, champion over Pareto over population', () => {
    const pts = scatterPoints(detail())
    expect(pts).toHaveLength(4)
    const kind = Object.fromEntries(pts.map((p) => [p.id, p.kind]))
    expect(kind).toEqual({ 3: 'champion', 5: 'pareto', 7: 'population', 8: 'population' })
    const c = pts.find((p) => p.id === 3)!
    expect([c.x, c.y]).toEqual([2, 0.9])
  })
  it('is empty without a detail', () => {
    expect(scatterPoints(null)).toEqual([])
  })
})

describe('candidate lists', () => {
  it('sorts by quality then id, independent of the payload order', () => {
    const rows = candidateRows(detail({ population: [cand(9, 0.5), cand(2, 0.5), cand(4, 0.8)] }), 'population')
    expect(rows.map((r) => r.id)).toEqual([4, 2, 9])
    expect(candidateRows(detail(), 'pareto').map((r) => r.id)).toEqual([3, 5])
  })
  it('steps with j/k and clamps at the ends', () => {
    const rows = [cand(1, 0.9), cand(2, 0.8), cand(3, 0.7)]
    expect(stepCandidate(rows, null, 1, 1)).toBe(2)
    expect(stepCandidate(rows, 3, 1, 1)).toBe(3)
    expect(stepCandidate(rows, 1, 1, -1)).toBe(1)
    expect(stepCandidate(rows, 99, 1, 1)).toBe(1)
    expect(stepCandidate([], 5, 1, 1)).toBe(5)
  })
})

describe('stable selection', () => {
  it('follows the champion with null and the pinned id otherwise', () => {
    const d = detail()
    expect(resolveSelection(d, null)).toMatchObject({ id: null, stale: false })
    expect(resolveSelection(d, null).candidate?.id).toBe(3)
    expect(resolveSelection(d, 7).candidate?.id).toBe(7)
  })
  it('keeps the pinned id when a new generation replaces the lists, and says it is stale', () => {
    const d1 = detail()
    const d2 = detail({ generation: 3, champion: cand(11, 0.95), pareto: [cand(11, 0.95)], population: [cand(11, 0.95), cand(12, 0.5)] })
    const sel = resolveSelection(d2, 7)
    expect(sel.id).toBe(7)
    expect(sel.stale).toBe(true)
    expect(sel.candidate).toBeNull()
    // the same pin is found again in the earlier detail
    expect(resolveSelection(d1, 7).stale).toBe(false)
    expect(findCandidate(d2, 11)?.id).toBe(11)
  })
  it('maps a selection to the REST key', () => {
    expect(candidateKey(null)).toBe('champion')
    expect(candidateKey(0)).toBe('0')
    expect(candidateKey(12)).toBe('12')
  })
})

describe('config', () => {
  it('rejects more elites than individuals', () => {
    expect(configProblem(DEFAULT_CONFIG)).toBeNull()
    expect(configProblem({ ...DEFAULT_CONFIG, population_size: 4, elite_count: 5 })).toMatch(/Elite/)
  })
  it('sanitises stored values by key and type', () => {
    const c = sanitizeConfig({ population_size: 8, backend: 'random_baseline', seed: 'x', unknown: 1 })
    expect(c.population_size).toBe(8)
    expect(c.backend).toBe('random_baseline')
    expect(c.seed).toBe(DEFAULT_CONFIG.seed)
    expect(c).not.toHaveProperty('unknown')
    expect(sanitizeConfig(null)).toEqual(DEFAULT_CONFIG)
  })
})

describe('toVisionProblem', () => {
  it('reads 409 as the tab limit for a new tab and as a changed tab for a replace', () => {
    expect(toVisionProblem('new_tab', 409, ['12 tabs are open'])).toEqual({ kind: 'limit', text: '12 tabs are open' })
    const r = toVisionProblem('replace', 409, ['stale'])
    expect(r.kind).toBe('stale')
    expect(r.text).toMatch(/changed/)
    expect(r.text).toMatch(/Nothing was overwritten/)
  })
  it('handles an evicted candidate and other failures', () => {
    expect(toVisionProblem('new_tab', 404, []).kind).toBe('gone')
    expect(toVisionProblem('replace', 422, ['bad graph'])).toEqual({ kind: 'other', text: 'bad graph' })
    expect(toVisionProblem('replace', 500, []).text).toMatch(/500/)
  })
})

describe('schema bounds of the config form', () => {
  it('reads the server bounds of every numeric config field and keeps the defaults inside them', async () => {
    const { resolveField } = await import('../../../lib/useSchemaField')
    const keys = Object.entries(DEFAULT_CONFIG).filter(([, v]) => typeof v === 'number')
    expect(keys.length).toBeGreaterThan(8)
    for (const [k, v] of keys) {
      const f = resolveField(k, 'EvolveConfigDto')
      expect(f, k).toBeDefined()
      expect(f!.min, k).toBeDefined()
      expect(f!.max, k).toBeDefined()
      expect(v as number, k).toBeGreaterThanOrEqual(f!.min!)
      expect(v as number, k).toBeLessThanOrEqual(f!.max!)
    }
    expect(resolveField('population_size', 'EvolveConfigDto')).toMatchObject({ min: 4, max: 200 })
    expect(resolveField('num_samples', 'BenchmarkRequest')).toMatchObject({ min: 4, max: 400 })
  })
})
