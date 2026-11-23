import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  NO_FILTER,
  asConfusion,
  asErrors,
  cellMix,
  confusionCells,
  curvesFromMetrics,
  detailFraction,
  detailText,
  filterErrors,
  finalFromMetrics,
  isNeutral,
  mergeMetrics,
  parseDetail,
  DEFAULT_PERTURB,
  type MetricRow,
} from './model'
import { LivePredictor } from './predictor'

const ep = (epoch: number, over: MetricRow = {}): MetricRow => ({ event: 'epoch', epoch, epochs: 5, train_loss: 1 / epoch, val_loss: 1.2 / epoch, train_acc: 0.5 + epoch / 20, val_acc: 0.4 + epoch / 20, lr: 0.001, ...over })

describe('metric series', () => {
  it('maps epoch rows to aligned chart data and ignores other events', () => {
    const c = curvesFromMetrics([ep(2), { event: 'final', accuracy: 0.9 }, ep(1), ep(3)])
    expect(c.loss[0]).toEqual([1, 2, 3])
    expect(c.loss[1]).toEqual([1, 0.5, 1 / 3])
    expect(c.acc[2][2]).toBeCloseTo(0.55)
    expect(c.best).toEqual({ epoch: 3, valAcc: expect.closeTo(0.55) })
    expect(c.lastEpoch).toBe(3)
    expect(c.epochs).toBe(5)
  })
  it('handles empty and malformed values as gaps', () => {
    expect(curvesFromMetrics([]).best).toBeNull()
    const c = curvesFromMetrics([ep(1, { val_loss: 'x', val_acc: null })])
    expect(c.loss[2]).toEqual([null])
    expect(c.acc[2]).toEqual([null])
  })
  it('merges the REST backlog with pushed rows without duplicates, in epoch order', () => {
    const rest = [ep(1), ep(2)]
    const pushed = [ep(2, { val_acc: 0.9 }), ep(3)]
    const m = mergeMetrics(rest, pushed)
    expect(m.filter((r) => r.event === 'epoch').map((r) => r.epoch)).toEqual([1, 2, 3])
    expect(m.find((r) => r.epoch === 2)?.val_acc).toBe(0.9)
    const withFinal = mergeMetrics(m, [{ event: 'final', accuracy: 0.8 }])
    expect(withFinal[withFinal.length - 1].event).toBe('final')
    expect(mergeMetrics(withFinal, [{ event: 'final', accuracy: 0.9 }]).filter((r) => r.event === 'final')).toHaveLength(1)
    // a late-arriving earlier epoch still sorts correctly
    expect(mergeMetrics([ep(3)], [ep(1)]).map((r) => r.epoch)).toEqual([1, 3])
  })
  it('reads the final row', () => {
    expect(finalFromMetrics([ep(1)])).toBeNull()
    expect(finalFromMetrics([{ event: 'final', accuracy: 0.9, macro_f1: 0.8, ms_per_roi: 0.3, params: 1000, onnx_kb: 12 }])).toEqual({ accuracy: 0.9, macroF1: 0.8, msPerRoi: 0.3, params: 1000, onnxKb: 12 })
  })
})

describe('job detail', () => {
  const d = parseDetail({ phase: 'train', epoch: 3, epochs: 10, batch: 20, batches: 40, eta_s: 65, elapsed_s: 30 })!
  it('parses and rejects garbage', () => {
    expect(d.epoch).toBe(3)
    expect(parseDetail(null)).toBeNull()
    expect(parseDetail({ phase: 'train' })).toBeNull()
  })
  it('computes the overall fraction', () => {
    expect(detailFraction(d)).toBeCloseTo(0.25)
    expect(detailFraction({ ...d, phase: 'val' })).toBeCloseTo(0.3)
    expect(detailFraction({ ...d, phase: 'export' })).toBe(1)
  })
  it('describes the phase with ETA', () => {
    expect(detailText(d)).toBe('Training · epoch 3/10 · batch 20/40 · ETA 1m 05s')
    expect(detailText({ ...d, phase: 'export' })).toBe('Exporting ONNX')
  })
})

describe('confusion matrix', () => {
  it('normalises per true class', () => {
    const cells = confusionCells([
      [8, 2],
      [0, 0],
    ])
    expect(cells[0]).toMatchObject({ count: 8, frac: 0.8, diagonal: true })
    expect(cells[1]).toMatchObject({ frac: 0.2, diagonal: false })
    expect(cells[2].frac).toBe(0) // empty row: no NaN
    expect(cellMix(0)).toBe(6)
    expect(cellMix(1)).toBe(86)
    expect(cellMix(5)).toBe(86)
  })
  it('parses the artifact', () => {
    expect(asConfusion({ classes: ['a', 'b'], matrix: [[1, 0], [2, 3]] })?.matrix[1]).toEqual([2, 3])
    expect(asConfusion({})).toBeNull()
  })
})

describe('misclassified filter', () => {
  const errors = asErrors([
    { id: 5, true: 'happy', pred: 'sad', conf: 0.7 },
    { id: 2, true: 'happy', pred: 'neutral', conf: 0.9 },
    { id: 9, true: 'sad', pred: 'happy', conf: 0.9 },
    { id: 1, true: 'sad', pred: 'neutral', conf: 0.3 },
    { nonsense: true },
  ])
  it('drops malformed rows and sorts by confidence then id', () => {
    expect(filterErrors(errors, NO_FILTER).map((e) => e.id)).toEqual([2, 9, 5, 1])
  })
  it('filters by true class, predicted class and confidence', () => {
    expect(filterErrors(errors, { ...NO_FILTER, trueClass: 'happy' }).map((e) => e.id)).toEqual([2, 5])
    expect(filterErrors(errors, { ...NO_FILTER, predClass: 'neutral' }).map((e) => e.id)).toEqual([2, 1])
    expect(filterErrors(errors, { trueClass: 'sad', predClass: 'neutral', minConf: 0.2 }).map((e) => e.id)).toEqual([1])
    expect(filterErrors(errors, { ...NO_FILTER, minConf: 0.8 }).map((e) => e.id)).toEqual([2, 9])
    expect(filterErrors(errors, { ...NO_FILTER, trueClass: 'none' })).toEqual([])
  })
})

describe('perturbation', () => {
  it('knows the neutral pad (blur < 3 is off)', () => {
    expect(isNeutral(DEFAULT_PERTURB)).toBe(true)
    expect(isNeutral({ ...DEFAULT_PERTURB, blur: 2 })).toBe(true)
    expect(isNeutral({ ...DEFAULT_PERTURB, blur: 3 })).toBe(false)
    expect(isNeutral({ ...DEFAULT_PERTURB, hflip: true })).toBe(false)
  })
})

describe('LivePredictor (stale responses)', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  function setup() {
    const resolvers = new Map<number, (v: string) => void>()
    const results: string[] = []
    const busy: boolean[] = []
    const signals: AbortSignal[] = []
    const p = new LivePredictor<number, string>({
      delayMs: 100,
      run: (req, signal) => {
        signals.push(signal)
        return new Promise((res) => resolvers.set(req, res))
      },
      onResult: (r) => results.push(r),
      onBusy: (b) => busy.push(b),
    })
    return { p, resolvers, results, busy, signals }
  }

  it('debounces bursts into one call', () => {
    const { p, resolvers } = setup()
    p.request(1)
    p.request(2)
    p.request(3)
    vi.advanceTimersByTime(99)
    expect(resolvers.size).toBe(0)
    vi.advanceTimersByTime(2)
    expect([...resolvers.keys()]).toEqual([3])
  })

  it('ignores an older response that arrives after a newer request', async () => {
    const { p, resolvers, results, signals } = setup()
    p.request(1)
    vi.advanceTimersByTime(100)
    p.request(2) // supersedes 1 while it is in flight
    expect(signals[0].aborted).toBe(true)
    vi.advanceTimersByTime(100)
    resolvers.get(2)!('two')
    await Promise.resolve()
    resolvers.get(1)!('one-late')
    await Promise.resolve()
    await Promise.resolve()
    expect(results).toEqual(['two'])
  })

  it('drops the old answer even when the newer one is still pending', async () => {
    const { p, resolvers, results, busy } = setup()
    p.request(1)
    vi.advanceTimersByTime(100)
    p.request(2)
    resolvers.get(1)!('one')
    await Promise.resolve()
    await Promise.resolve()
    expect(results).toEqual([])
    expect(busy[busy.length - 1]).toBe(true)
  })

  it('cancel and dispose silence in-flight answers', async () => {
    const { p, resolvers, results, busy } = setup()
    p.request(1, true)
    p.cancel()
    resolvers.get(1)!('x')
    await Promise.resolve()
    await Promise.resolve()
    expect(results).toEqual([])
    expect(busy[busy.length - 1]).toBe(false)
    p.dispose()
    p.request(2)
    vi.advanceTimersByTime(500)
    expect(resolvers.has(2)).toBe(false)
  })
})
