import { describe, expect, it } from 'vitest'
import { clampFrame, debugErrorKind, frameImageUrl, markerBuckets, markerKind, nextMarked, playNext, stageSummary, stageTone, victimJump, type FrameRow, type VictimRow } from './debugModel'

const row = (index: number, p: Partial<FrameRow> = {}): FrameRow => ({ index, t: index / 12, tile: [0, 0, 0], visible_left: [], visible_right: [], ...p })
const frames: FrameRow[] = [
  row(0),
  row(1, { visible_left: [0] }),
  row(2, { visible_left: [0], visible_right: [1] }),
  row(3, { cam: 'left', detection: { label: 'sad', conf: 0.9 }, visible_left: [0] }),
  row(4),
  row(5, { cam: 'right', detection: { label: 'cognitive', conf: 0.9 } }),
]

describe('timeline markers', () => {
  it('detected beats visible and only counts on the detecting camera', () => {
    expect(markerKind(frames[3], 'left')).toBe('detected')
    expect(markerKind(frames[3], 'right')).toBe('none')
    expect(markerKind(frames[2], 'right')).toBe('visible')
    expect(markerKind(frames[0], 'left')).toBe('none')
  })
  it('squashes long runs into buckets keeping the strongest marker', () => {
    const many = Array.from({ length: 1000 }, (_, i) => row(i, i === 503 ? { visible_left: [0] } : i === 504 ? { cam: 'left', detection: { label: 'x', conf: 1 } } : {}))
    const b = markerBuckets(many, 'left', 100)
    expect(b.length).toBe(100)
    expect(b[50]).toEqual({ start: 500, end: 509, kind: 'detected' })
    expect(b.filter((x) => x.kind !== 'none')).toHaveLength(1)
    expect(markerBuckets([], 'left')).toEqual([])
  })
})

describe('stepping and playing', () => {
  it('clamps frame indexes', () => {
    expect(clampFrame(-3, 6)).toBe(0)
    expect(clampFrame(99, 6)).toBe(5)
    expect(clampFrame(2.6, 6)).toBe(3)
    expect(clampFrame(4, 0)).toBe(0)
  })
  it('finds the next and previous marked frame', () => {
    expect(nextMarked(frames, 0, 1, 'left')).toBe(1)
    expect(nextMarked(frames, 3, 1, 'left')).toBeNull()
    expect(nextMarked(frames, 5, -1, 'left')).toBe(3)
    expect(nextMarked(frames, 0, 1, 'left', 'detected')).toBe(3)
    expect(nextMarked(frames, 0, 1, 'right', 'detected')).toBe(5)
  })
  it('stops playing at the last frame', () => {
    expect(playNext(2, 6)).toBe(3)
    expect(playNext(5, 6)).toBeNull()
  })
})

describe('victims and errors', () => {
  const v = (p: Partial<VictimRow>): VictimRow => ({ index: 0, label: 'x', type: 'smiley', status: 'MISSED', visible_frames: 0, detail: '', stages: {}, ...p })
  it('jumps to the best frame and camera, nowhere when never visible', () => {
    expect(victimJump(v({ best_frame: 12, best_cam: 'right' }))).toEqual({ frame: 12, cam: 'right' })
    expect(victimJump(v({}))).toBeNull()
  })
  it('classifies failures: busy, no debug data, missing, other', () => {
    expect(debugErrorKind(409, 'eval is running')).toBe('busy')
    expect(debugErrorKind(404, 'this run has no debug data, re-run the eval')).toBe('nodata')
    expect(debugErrorKind(404, 'no such frame')).toBe('missing')
    expect(debugErrorKind(503, 'Engine is not running')).toBe('error')
  })
  it('tones only reported as good and real losses as bad', () => {
    expect(stageTone('reported')).toBe('good')
    expect(stageTone('classifier')).toBe('bad')
    expect(stageTone('signal_gate')).toBe('bad')
    expect(stageTone('n/a')).toBe('neutral')
    expect(stageTone('not_visible')).toBe('neutral')
    expect(stageTone(null)).toBe('neutral')
  })
  it('builds safe image urls and stage summaries', () => {
    expect(frameImageUrl('r 1', 'c', 3, 'left')).toBe('/api/runs/r%201/debug/c/frames/3/image?cam=left')
    expect(frameImageUrl('r', 'c', 3, 'right', 7)).toBe('/api/runs/r/debug/c/frames/3/image?cam=right&node=7')
    expect(stageSummary({ contour: 'pass', shape_gate: 'fail', classifier: 'skipped' })).toBe('contour pass, shape_gate fail, classifier skipped')
  })
})
