import { describe, expect, it } from 'vitest'
import { artifactUrl, rowsFromMetrics, statusLabel, statusVariant, victimsFromResult } from './model'

const row = (over: Record<string, unknown>) => ({
  event: 'combo',
  combo: 'P1: A',
  slug: 'p1-a',
  f1: 0.5,
  tp: 1,
  fp: 0,
  fn: 1,
  map_pct: 80,
  vision_ms: 3.2,
  speed: 0.28,
  ...over,
})

describe('rowsFromMetrics', () => {
  it('keeps only combo rows, maps the fields and ranks by F1, then map %, then vision time', () => {
    const rows = rowsFromMetrics([
      { event: 'progress', step: 1 },
      row({ slug: 'a', combo: 'A', f1: 0.5, map_pct: 70, vision_ms: 9 }),
      row({ slug: 'b', combo: 'B', f1: 0.9, map_pct: 60 }),
      row({ slug: 'c', combo: 'C', f1: 0.5, map_pct: 70, vision_ms: 2 }),
    ])
    expect(rows.map((r) => r.slug)).toEqual(['b', 'c', 'a'])
    expect(rows[0]).toMatchObject({ combo: 'B', f1: 0.9, mapPct: 60, tp: 1, fp: 0, fn: 1, speed: 0.28 })
  })

  it('lets the newest row of a combo win and defaults missing numbers to 0', () => {
    const rows = rowsFromMetrics([row({ f1: 0.1 }), { event: 'combo', combo: 'P1: A', slug: 'p1-a' }])
    expect(rows).toHaveLength(1)
    expect(rows[0].f1).toBe(0)
    expect(rows[0].visionMs).toBe(0)
  })
})

describe('victimsFromResult', () => {
  it('maps victims, poses and artifact paths', () => {
    const v = victimsFromResult({
      victims: [
        { index: 0, expected: '(1,2) north smiley happy', detected: '(1,2) north happy', status: 'MATCH', snapshot: 'combos/a/victims/0_snap.png', annotated: null, pose: { x: 1, y: 0, z: 2, yaw: 0.5 } },
        { expected: '(3,3) east harmed', detected: '(missed)', status: 'MISSED', pose: null },
      ],
    })
    expect(v).toHaveLength(2)
    expect(v[0].pose).toEqual({ x: 1, y: 0, z: 2, yaw: 0.5 })
    expect(v[0].snapshot).toBe('combos/a/victims/0_snap.png')
    expect(v[1]).toMatchObject({ index: 1, pose: null, snapshot: null })
  })

  it('returns an empty list for anything that is not a result file', () => {
    expect(victimsFromResult(null)).toEqual([])
    expect(victimsFromResult({ victims: 'x' })).toEqual([])
  })
})

describe('status badges', () => {
  it('uses danger only for missed victims', () => {
    expect(statusVariant('MISSED')).toBe('danger')
    expect(statusVariant('MATCH')).toBe('neutral')
    expect(statusVariant('WRONG_TYPE')).toBe('outline')
    expect(statusVariant('FALSE_POS')).toBe('outline')
  })
  it('has readable labels', () => {
    expect(statusLabel('WRONG_TYPE')).toBe('Wrong type')
    expect(statusLabel('SOMETHING')).toBe('SOMETHING')
  })
})

describe('artifactUrl', () => {
  it('encodes each segment but keeps the slashes', () => {
    expect(artifactUrl('r 1', 'combos/p1-a/victims/0_snap.png')).toBe('/api/runs/r%201/artifacts/combos/p1-a/victims/0_snap.png')
  })
})
