import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { CandidateDto, EvolveDetail } from './model'
import { DETAIL_THROTTLE_MS, ingest, resetFeed, useEvolve } from './store'

const cand = (id: number): CandidateDto => ({ id, generation: 1, quality: 0.5, ops: [], metrics: { fitness: 1, train_f1: 1, val_f1: 1, mean_iou: 1, precision: 1, recall: 1, avg_fp_per_frame: 0, avg_ms: 1, active_nodes: 1 } })
const detail = (over: Partial<EvolveDetail> = {}): EvolveDetail => ({
  job_id: 'j1', state: 'running', backend: 'b', target_mode: 'roi_finder', benchmark_id: 'x', n_samples: 4, seed: 1, generation: 1, max_generations: 5,
  gen_size: 4, gen_done: 0, evals_total: 0, evals_per_sec: 0, elapsed_s: 1, status_text: '', partial: false, history: [], champion: cand(1), pareto: [cand(1)], population: [cand(1)], ...over,
})

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(1_000_000)
  resetFeed()
  useEvolve.setState({ jobId: null, detail: null, intent: null, selected: null, sample: 0, lost: false })
  useEvolve.getState().follow('j1')
})
afterEach(() => vi.useRealTimers())

describe('live feed', () => {
  it('applies the first update at once and collapses a burst into the newest one', () => {
    ingest(detail({ elapsed_s: 1 }))
    expect(useEvolve.getState().detail?.elapsed_s).toBe(1)
    ingest(detail({ elapsed_s: 2, gen_done: 1 }))
    ingest(detail({ elapsed_s: 3, gen_done: 2 }))
    ingest(detail({ elapsed_s: 4, gen_done: 3 }))
    expect(useEvolve.getState().detail?.elapsed_s).toBe(1) // throttled
    vi.advanceTimersByTime(DETAIL_THROTTLE_MS + 1)
    expect(useEvolve.getState().detail?.elapsed_s).toBe(4)
  })

  it('shows a state change immediately', () => {
    ingest(detail({ elapsed_s: 1 }))
    ingest(detail({ elapsed_s: 2, state: 'paused' }))
    expect(useEvolve.getState().detail?.state).toBe('paused')
  })

  it('ignores another job and older payloads', () => {
    ingest(detail({ elapsed_s: 5 }))
    ingest(detail({ job_id: 'other', elapsed_s: 9 }))
    expect(useEvolve.getState().detail?.job_id).toBe('j1')
    vi.advanceTimersByTime(DETAIL_THROTTLE_MS + 1)
    ingest(detail({ elapsed_s: 2 }))
    expect(useEvolve.getState().detail?.elapsed_s).toBe(5)
  })

  it('keeps the identity of unchanged candidates between ticks', () => {
    ingest(detail({ elapsed_s: 1 }))
    const before = useEvolve.getState().detail!
    vi.advanceTimersByTime(DETAIL_THROTTLE_MS + 1)
    ingest(JSON.parse(JSON.stringify(detail({ elapsed_s: 2, gen_done: 2 }))))
    const after = useEvolve.getState().detail!
    expect(after.pareto).toBe(before.pareto)
    expect(after.population).toBe(before.population)
  })

  it('leaves the selection alone when a new generation arrives', () => {
    ingest(detail())
    useEvolve.getState().select(7)
    vi.advanceTimersByTime(DETAIL_THROTTLE_MS + 1)
    ingest(detail({ elapsed_s: 9, generation: 2, champion: cand(20), pareto: [cand(20)], population: [cand(20)] }))
    expect(useEvolve.getState().selected).toBe(7)
  })

  it('settles the pause intent when the server pauses', () => {
    ingest(detail())
    useEvolve.getState().setIntent('pause')
    ingest(detail({ elapsed_s: 2, state: 'paused' }))
    expect(useEvolve.getState().intent).toBeNull()
  })
})
