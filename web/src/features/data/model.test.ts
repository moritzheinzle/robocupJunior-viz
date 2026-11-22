import { describe, expect, it } from 'vitest'
import {
  applyGenPreset,
  asCaptureMeta,
  categoryCounts,
  classCount,
  classCountsFromMetrics,
  datasetName,
  outDirFor,
  pushCapture,
  samplesPerClass,
  type AppSettings,
  type CaptureEntry,
} from './model'

const entry = (seq: number): CaptureEntry => ({ seq, meta: { capture_seq: seq, label: 'happy' } as CaptureEntry['meta'] })

describe('class estimate', () => {
  it('counts classes per preset, grouping fakes into unknown', () => {
    expect(classCount(0, true)).toBe(4)
    expect(classCount(1, true)).toBe(5)
    expect(classCount(3, true)).toBe(3)
    expect(classCount(4, true)).toBe(1)
    expect(classCount(2, true)).toBe(4)
    expect(classCount(2, false)).toBe(19)
    expect(classCount(8, false)).toBe(16)
  })
  it('spreads samples evenly and never returns 0', () => {
    expect(samplesPerClass(200, 1, true)).toBe(40)
    expect(samplesPerClass(2, 2, false)).toBe(1)
    expect(samplesPerClass(100, 99, true)).toBe(20) // unknown preset index falls back to the 5-class preset
  })
})

describe('dataset names', () => {
  it('maps a free name to datasets/<name>', () => {
    expect(outDirFor('My set 1')).toBe('datasets/My_set_1')
    expect(outDirFor('  ')).toBe('datasets/dataset')
    expect(outDirFor('../x')).toBe('datasets/x')
    expect(datasetName('datasets/foo')).toBe('foo')
  })
})

describe('applyGenPreset', () => {
  it('replaces data.generate and the smiley style, keeping the rest', () => {
    const s = { data: { generate: { mode: 'fast2d' }, studio: { category: 'all', smiley: { enabled: true } } }, arena: { a: 1 } } as unknown as AppSettings
    const out = applyGenPreset(s, { generate: { mode: 'pbr3d' }, smiley: { enabled: false } } as never)
    expect(out.data.generate.mode).toBe('pbr3d')
    expect(out.data.studio.smiley.enabled).toBe(false)
    expect(out.data.studio.category).toBe('all')
    expect((out as unknown as { arena: unknown }).arena).toEqual({ a: 1 })
  })
})

describe('capture history', () => {
  it('keeps the newest first, unique and capped', () => {
    let h: CaptureEntry[] = []
    for (let i = 1; i <= 10; i++) h = pushCapture(h, entry(i))
    expect(h.map((e) => e.seq)).toEqual([10, 9, 8, 7, 6, 5, 4, 3])
    expect(pushCapture(h, entry(8)).map((e) => e.seq).slice(0, 3)).toEqual([8, 10, 9])
  })
  it('only accepts capture meta', () => {
    expect(asCaptureMeta(null)).toBeNull()
    expect(asCaptureMeta({ capture_seq: 3, label: 'sad' })?.label).toBe('sad')
  })
})

describe('misc', () => {
  it('counts victims per category', () => {
    expect(categoryCounts([{ category: 'smiley' }, { category: 'smiley' }, { category: 'fake' }])).toEqual({ all: 3, smiley: 2, cognitive: 0, fake: 1 })
  })
  it('reads class counts from metrics, largest first', () => {
    const rows = [{ event: 'class_count', label: 'sad', count: 3 }, { event: 'dataset', total: 9 }, { event: 'class_count', label: 'happy', count: 6 }]
    expect(classCountsFromMetrics(rows)).toEqual([{ label: 'happy', count: 6 }, { label: 'sad', count: 3 }])
  })
})
