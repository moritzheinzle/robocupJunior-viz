import { describe, expect, it } from 'vitest'
import { buildCharts, compareCharts, decimateIndices, defaultEvent, filterDiff, groupOf, mergeRows, RUN_STYLES, styleSignature } from './metrics'
import type { CompareResult, ConfigDiffEntry } from './model'

describe('metric rows', () => {
  it('collapses the overlap of backlog and live pushes and orders by t', () => {
    const a = { t: 1, event: 'epoch', epoch: 1 }
    const b = { t: 2, event: 'epoch', epoch: 2 }
    const c = { t: 3, event: 'epoch', epoch: 3 }
    expect(mergeRows([b], [a, b, c])).toEqual([a, b, c])
    expect(mergeRows([c], [{ ...b }])).toEqual([b, c])
  })
  it('keeps arrival order when rows have no timestamp', () => {
    expect(mergeRows([{ v: 2 }], [{ v: 1 }])).toEqual([{ v: 2 }, { v: 1 }])
  })
  it('prefers epoch, else the biggest event', () => {
    expect(defaultEvent({ final: 1, epoch: 3 })).toBe('epoch')
    expect(defaultEvent({ a: 1, b: 9 })).toBe('b')
    expect(defaultEvent({})).toBe('default')
  })
})

describe('run charts', () => {
  const rows = [
    { event: 'epoch', epoch: 1, train_loss: 1, val_loss: 1.2, lr: 0.1 },
    { event: 'epoch', epoch: 2, train_loss: 0.5, val_loss: null, lr: 0.1 },
    { event: 'final', acc: 0.9 },
  ]
  it('overlays train/val pairs, keeps nulls and ignores other events', () => {
    const r = buildCharts(rows, 'epoch')
    expect(r.xKey).toBe('epoch')
    expect(r.charts.map((c) => c.id)).toEqual(['loss', 'lr'])
    const loss = r.charts[0]
    expect(loss.labels).toEqual(['train', 'val'])
    expect(loss.data).toEqual([[1, 2], [1, 0.5], [1.2, null]])
  })
  it('falls back to the row index as x', () => {
    const r = buildCharts([{ v: 3 }, { v: 4 }], 'default')
    expect(r.xKey).toBe('index')
    expect(r.charts[0].data).toEqual([[0, 1], [3, 4]])
  })
  it('groups by prefix', () => {
    expect(groupOf('val_acc')).toEqual({ group: 'acc', member: 'val' })
    expect(groupOf('fitness')).toEqual({ group: 'fitness', member: 'fitness' })
  })
  it('decimates but keeps the spike', () => {
    const y = Array.from({ length: 10_000 }, (_, i) => (i === 4321 ? 99 : Math.sin(i / 50)))
    const idx = decimateIndices(y.length, [y], 400)
    expect(idx.length).toBeLessThanOrEqual(400)
    expect(idx).toContain(4321)
    expect(idx[0]).toBe(0)
    expect(idx.at(-1)).toBe(9999)
    const r = buildCharts(y.map((v, i) => ({ step: i, v })), 'default', 'step', 400)
    expect(r.decimated).toBe(true)
    expect(r.charts[0].total).toBe(10_000)
  })
})

const result = (over: Partial<CompareResult['metrics']> = {}): CompareResult => ({
  runs: [],
  config_diff: [],
  metrics: { x_key: 'epoch', event: 'epoch', events: { a: { epoch: 3 }, b: { epoch: 3 }, c: { final: 1 } }, x: [1, 2, 3], total_points: 3, downsampled: false, series: { val_acc: { a: [0.1, null, 0.3], b: [0.2, 0.3, 0.4] }, loss: { a: [1, 2, 3] } }, ...over },
})

describe('compare series mapping', () => {
  it('orders columns by ids, keeps nulls as gaps and fills missing runs with nulls', () => {
    const c = compareCharts(result(), ['b', 'a', 'c'])
    const acc = c.charts.find((x) => x.key === 'val_acc')!
    expect(acc.data).toEqual([[1, 2, 3], [0.2, 0.3, 0.4], [0.1, null, 0.3], [null, null, null]])
    expect(acc.has).toEqual([true, true, false])
    expect(c.charts.map((x) => x.key)).toEqual(['loss', 'val_acc'])
  })
  it('reports runs without the event and shifts t to start at zero', () => {
    const c = compareCharts(result({ x_key: 't', x: [100, 102, 105] }), ['a', 'b', 'c'])
    expect(c.missingEvent).toEqual(['c'])
    expect(c.charts[0].data[0]).toEqual([0, 2, 5])
    expect(c.xLabel).toBe('t (s)')
  })
})

describe('run styles', () => {
  it('are pairwise distinct and never differ by colour alone', () => {
    const sigs = new Set(RUN_STYLES.map(styleSignature))
    expect(RUN_STYLES).toHaveLength(4)
    expect(sigs.size).toBe(4)
    expect(new Set(RUN_STYLES.map((s) => s.marker)).size).toBe(4)
    expect(new Set(RUN_STYLES.map((s) => s.dash.join(','))).size).toBe(4)
  })
})

describe('config diff filter', () => {
  const e = (path: string, equal: boolean, vals: [unknown, unknown]): ConfigDiffEntry => ({ path, equal, present: { a: true, b: true }, values: { a: vals[0], b: vals[1] } })
  const entries = [e('lr', false, [0.1, 0.2]), e('epochs', true, [5, 5]), e('opt.name', false, ['sgd', 'adam'])]
  it('shows only differences by default and filters by path or value', () => {
    expect(filterDiff(entries, true, '').map((x) => x.path)).toEqual(['lr', 'opt.name'])
    expect(filterDiff(entries, false, '').length).toBe(3)
    expect(filterDiff(entries, false, 'ADAM').map((x) => x.path)).toEqual(['opt.name'])
    expect(filterDiff(entries, true, 'epochs')).toEqual([])
  })
})
