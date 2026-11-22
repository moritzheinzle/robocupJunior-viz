import { describe, expect, it } from 'vitest'
import type { View } from '../arena/map/draw'
import { focusIssue, focusTile, groupIssues, markersForLevel } from './focus'
import { edgeBand, hitTest, rectCells, sampleSegment, victimAt, victimFraction, victimPoint } from './hit'
import type { IssueDto, VictimDoc } from './types'
import { makeVictim } from './victims'

const grid = { cols: 6, rows: 4 }
const view = (scale: number, ox = 20, oy = 30): View => ({ scale, ox, oy })

describe('hitTest at several zooms', () => {
  for (const scale of [16, 32, 64, 140, 300]) {
    const v = view(scale)
    const at = (gx: number, gy: number) => hitTest(v, grid, v.ox + gx * scale, v.oy + gy * scale)

    it(`tile centre has a tile and no edge at ${scale}px`, () => {
      const h = at(2.5, 1.5)
      expect(h).toMatchObject({ inside: true, col: 2, row: 1 })
      expect(h.edge).toBeNull()
      expect(h.fx).toBeCloseTo(0.5)
    })

    it(`picks the nearest wall edge at ${scale}px`, () => {
      const e = Math.min(0.1, edgeBand(scale) / 2)
      expect(at(2.5, 1 + e).edge).toEqual({ o: 'h', col: 2, row: 1 }) // top edge of (2,1)
      expect(at(2.5, 2 - e).edge).toEqual({ o: 'h', col: 2, row: 2 }) // bottom = top of (2,2)
      expect(at(2 + e, 1.5).edge).toEqual({ o: 'v', col: 2, row: 1 })
      expect(at(3 - e, 1.5).edge).toEqual({ o: 'v', col: 3, row: 1 })
    })

    it(`the same edge is found from both neighbours at ${scale}px`, () => {
      const e = Math.min(0.1, edgeBand(scale) / 2)
      expect(at(2.5, 2 + e).edge).toEqual({ o: 'h', col: 2, row: 2 })
      expect(at(2.5, 2 - e).edge).toEqual({ o: 'h', col: 2, row: 2 })
    })
  }

  it('the edge band is wider in tiles when zoomed out and clamped', () => {
    expect(edgeBand(16)).toBe(0.4)
    expect(edgeBand(60)).toBeCloseTo(0.2)
    expect(edgeBand(500)).toBe(0.18)
  })

  it('reports the nearest side and ignores points far outside the grid', () => {
    const v = view(64)
    expect(hitTest(v, grid, v.ox + 64 * 2.9, v.oy + 64 * 1.5).side).toBe('E')
    expect(hitTest(v, grid, v.ox + 64 * 2.1, v.oy + 64 * 1.5).side).toBe('W')
    expect(hitTest(v, grid, v.ox + 64 * 2.5, v.oy + 64 * 1.1).side).toBe('N')
    expect(hitTest(v, grid, v.ox + 64 * 2.5, v.oy + 64 * 1.9).side).toBe('S')
    const far = hitTest(v, grid, v.ox - 400, v.oy - 400)
    expect(far.inside).toBe(false)
    expect(far.edge).toBeNull()
  })

  it('outer walls are reachable from just outside the grid, but not edges beyond it', () => {
    const v = view(64)
    expect(hitTest(v, grid, v.ox + 64 * 2.5, v.oy - 5).edge).toEqual({ o: 'h', col: 2, row: 0 })
    expect(hitTest(v, grid, v.ox + 64 * 6 + 4, v.oy + 64 * 1.5).edge).toEqual({ o: 'v', col: 6, row: 1 })
    expect(hitTest(v, grid, v.ox + 64 * 7.2, v.oy + 64 * 1.5).edge).toBeNull()
  })
})

describe('victims on canvas', () => {
  const mk = (id: string, side: VictimDoc['side'], x: number): VictimDoc => makeVictim(id, { level: 0, col: 1, row: 1, side, x }, { kind: 'happy', rings: [] })

  it('victimFraction clamps and snaps', () => {
    expect(victimFraction({ fx: 0.5, fy: 0.05 }, 'N')).toBe(0.5)
    expect(victimFraction({ fx: 0.01, fy: 0.05 }, 'N')).toBe(0.15)
    expect(victimFraction({ fx: 0.33, fy: 0.05 }, 'S')).toBe(0.65)
  })

  it('victimPoint lies on the wall of its side, inset into the tile', () => {
    const v = view(100, 0, 0)
    expect(victimPoint(v, mk('a', 'N', 0.5), 10)).toEqual([150, 110])
    expect(victimPoint(v, mk('a', 'S', 0.25), 10)).toEqual([175, 190])
    expect(victimPoint(v, mk('a', 'E', 0.25), 10)).toEqual([190, 125])
    expect(victimPoint(v, mk('a', 'W', 0.25), 10)).toEqual([110, 175])
  })

  it('victimAt returns the closest marker on the level within the radius', () => {
    const v = view(100, 0, 0)
    const list = [mk('a', 'N', 0.5), mk('b', 'E', 0.5)]
    const [ax, ay] = victimPoint(v, list[0])
    expect(victimAt(v, list, 0, ax + 3, ay - 2)?.id).toBe('a')
    expect(victimAt(v, list, 0, ax + 60, ay)).toBeUndefined()
    expect(victimAt(v, list, 1, ax, ay)).toBeUndefined()
  })
})

describe('sampling and rectangles', () => {
  it('sampleSegment never leaves gaps larger than the step', () => {
    const pts = sampleSegment([0, 0], [100, 0], 8)
    expect(pts.at(-1)).toEqual([100, 0])
    let prev = 0
    for (const [x] of pts) {
      expect(x - prev).toBeLessThanOrEqual(8)
      prev = x
    }
  })
  it('rectCells is inclusive, order independent and clipped', () => {
    expect(rectCells({ col: 2, row: 1 }, { col: 0, row: 0 }, grid)).toHaveLength(6)
    expect(rectCells({ col: 5, row: 3 }, { col: 9, row: 9 }, grid)).toEqual([{ col: 5, row: 3 }])
  })
})

describe('issue focus', () => {
  const size = { w: 800, h: 600 }
  const issue: IssueDto = { code: 'victim.no_wall', severity: 'error', message: 'x', level: 1, col: 4, row: 2, side: 'N' }

  it('centres the issue tile and zooms in to at least 64 px', () => {
    const f = focusIssue(view(20), size, issue)
    expect(f.view.scale).toBe(64)
    expect(f.level).toBe(1)
    expect(f.view.ox + 4.5 * f.view.scale).toBeCloseTo(400)
    expect(f.view.oy + 2.5 * f.view.scale).toBeCloseTo(300)
  })
  it('keeps a closer zoom and clamps to the max scale', () => {
    expect(focusTile(view(120), size, 0, 0).scale).toBe(120)
    expect(focusTile(view(20), size, 0, 0, 9999).scale).toBe(400)
  })
  it('groups by severity and marks tiles of one level with the strongest severity', () => {
    const w: IssueDto = { ...issue, severity: 'warning', col: 4, row: 2 }
    const other: IssueDto = { ...issue, level: 0, col: 1, row: 1 }
    const g = groupIssues([w, issue, other])
    expect(g.errors).toHaveLength(2)
    expect(g.warnings).toHaveLength(1)
    const m = markersForLevel([w, issue, other], 1)
    expect(m.get('4,2')).toBe('error')
    expect(m.size).toBe(1)
  })
})
