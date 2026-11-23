import { describe, expect, it } from 'vitest'
import { applyAction, blankDoc, tileAt, type Action } from './edit'
import { describeLoss, lossIsEmpty, resizeLoss } from './resize'
import { makeVictim } from './victims'
import type { MazeDoc, Side } from './types'

const run = (d: MazeDoc, ...a: Action[]) => a.reduce(applyAction, d)
const grow = (d: MazeDoc, side: Side) => run(d, { type: 'resize', side, delta: 1 })
const shrink = (d: MazeDoc, side: Side) => run(d, { type: 'resize', side, delta: -1 })

/** Every perimeter side of every level-0 tile has a wall. */
function sealed(d: MazeDoc): boolean {
  return d.tiles.every((t) => {
    if (t.surface === 'ramp') return true
    return (t.row > 0 || t.walls.N) && (t.row < d.rows - 1 || t.walls.S) && (t.col > 0 || t.walls.W) && (t.col < d.cols - 1 || t.walls.E)
  })
}

describe('grid resize', () => {
  it('adds a line on every edge, keeps the perimeter sealed and shifts content', () => {
    let d = blankDoc(4, 3, 'T')
    d = run(d, { type: 'setStart', col: 1, row: 1 })
    for (const side of ['N', 'S', 'W', 'E'] as Side[]) {
      const next = grow(d, side)
      expect(next.cols * next.rows).toBeGreaterThan(d.cols * d.rows)
      expect(next.tiles).toHaveLength(next.cols * next.rows)
      expect(sealed(next)).toBe(true)
      d = next
    }
    expect(d.cols).toBe(6)
    expect(d.rows).toBe(5)
    expect(d.start).toMatchObject({ col: 2, row: 2 })
  })

  it('opens the old wall to the new line unless a victim sits on it, and is lossless inside', () => {
    let d = blankDoc(3, 3, 'T')
    d = run(d, { type: 'addVictim', victim: makeVictim('a', { level: 0, col: 1, row: 0, side: 'N', x: 0.5 }, { kind: 'happy', rings: [] }) })
    const g = grow(d, 'N')
    expect(tileAt(g, 0, 0, 1)!.walls.N).toBe(false)
    expect(tileAt(g, 0, 0, 0)!.walls.S).toBe(false)
    expect(tileAt(g, 0, 1, 1)!.walls.N).toBe(true)
    expect(g.victims[0]).toMatchObject({ col: 1, row: 1, side: 'N' })
    // shrinking again returns the original layout apart from the reopened wall
    const back = shrink(g, 'N')
    expect(back.rows).toBe(3)
    expect(back.victims).toEqual(d.victims)
    expect(sealed(back)).toBe(true)
  })

  it('reports and applies the loss of a removal in one undoable action', () => {
    let d = blankDoc(4, 4, 'T')
    d = run(d, { type: 'toggleWall', level: 0, col: 3, row: 3, side: 'W' }, { type: 'ramp', level: 0, col: 3, row: 2, direction: 'N' })
    d = run(d, { type: 'addVictim', victim: makeVictim('a', { level: 0, col: 3, row: 3, side: 'S', x: 0.5 }, { kind: 'happy', rings: [] }) })
    const loss = resizeLoss(d, 'E', 1)
    expect(lossIsEmpty(loss)).toBe(false)
    expect(loss).toMatchObject({ victims: 1, ramps: 1 })
    expect(describeLoss(loss)).toContain('1 victim')
    const s = shrink(d, 'E')
    expect(s.cols).toBe(3)
    expect(s.victims).toHaveLength(0)
    expect(s.tiles.some((t) => t.surface === 'ramp')).toBe(false)
    expect(sealed(s)).toBe(true)
  })

  it('an empty edge line is lossless to remove, and the start stays valid', () => {
    let d = blankDoc(4, 4, 'T')
    expect(lossIsEmpty(resizeLoss(d, 'S', 1))).toBe(true) // perimeter walls are rebuilt, nothing else is in the line
    d = run(d, { type: 'setStart', col: 0, row: 0 })
    expect(resizeLoss(d, 'N', 1).startMoves).toBe(true)
    d = run(d, { type: 'resize', side: 'N', delta: -1 })
    expect(d.start).toMatchObject({ col: 0, row: 0 })
  })

  it('refuses sizes outside 1..64', () => {
    const d = blankDoc(1, 1)
    expect(shrink(d, 'N')).toBe(d)
    expect(shrink(d, 'W')).toBe(d)
    const big = blankDoc(64, 2)
    expect(grow(big, 'E')).toBe(big)
  })
})

describe('ramp edit', () => {
  const withRamp = () => run(blankDoc(4, 4, 'T'), { type: 'ramp', level: 0, col: 1, row: 1, direction: 'E' })

  it('updates direction and height, no-ops return the same doc', () => {
    const d = withRamp()
    const u = run(d, { type: 'updateRamp', level: 0, col: 1, row: 1, direction: 'S', end_elevation_mm: 40 })
    expect(u.tiles.find((t) => t.surface === 'ramp')!.ramp).toEqual({ direction: 'S', end_elevation_mm: 40 })
    expect(applyAction(u, { type: 'updateRamp', level: 0, col: 1, row: 1, direction: 'S' })).toBe(u)
    expect(applyAction(d, { type: 'updateRamp', level: 0, col: 0, row: 0, direction: 'S' })).toBe(d)
  })

  it('moves a ramp, refusing out of bounds or onto another ramp', () => {
    let d = run(withRamp(), { type: 'ramp', level: 0, col: 2, row: 1, direction: 'E' })
    expect(applyAction(d, { type: 'moveRamp', level: 0, col: 1, row: 1, toCol: 2, toRow: 1 })).toBe(d)
    expect(applyAction(d, { type: 'moveRamp', level: 0, col: 1, row: 1, toCol: -1, toRow: 1 })).toBe(d)
    d = run(d, { type: 'moveRamp', level: 0, col: 1, row: 1, toCol: 1, toRow: 2 })
    expect(d.tiles.some((t) => t.surface === 'ramp' && t.col === 1 && t.row === 2)).toBe(true)
    expect(d.tiles.some((t) => t.surface === 'ramp' && t.col === 1 && t.row === 1)).toBe(false)
  })
})
