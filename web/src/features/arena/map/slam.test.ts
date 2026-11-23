import { describe, expect, it } from 'vitest'
import type { MapTile } from './model'
import { classifyEdges, pushTrail, tofRays } from './slam'

const tile = (col: number, row: number, walls: Partial<MapTile['walls']>): MapTile => ({
  col,
  row,
  surface: 'standard',
  hazard: false,
  bump: false,
  void: false,
  walls: { N: false, E: false, S: false, W: false, ...walls },
  victims: [],
  obstacles: [],
})

describe('tofRays', () => {
  it('casts beams from the mounts along the robot axes', () => {
    const rays = tofRays(1, 1, 0, { front_left: 0.3, back: 0.5, left_front: 0.8 })
    const fl = rays.find((r) => r.key === 'front_left')!
    expect(fl.x0).toBeCloseTo(1 + 0.04 * 1, 6) // yaw 0: left = +x, forward = +z
    expect(fl.z1 - fl.z0).toBeCloseTo(0.3, 6)
    const back = rays.find((r) => r.key === 'back')!
    expect(back.z1).toBeLessThan(back.z0)
    expect(rays.find((r) => r.key === 'left_front')!.hit).toBe(false) // max range = no hit
    expect(fl.hit && !fl.warn).toBe(true)
  })

  it('flags readings under the safety threshold and rotates with the yaw', () => {
    const [r] = tofRays(0, 0, 90, { back: 0.1 })
    expect(r.warn).toBe(true)
    expect(r.x1 - r.x0).toBeCloseTo(-0.1, 6) // yaw 90 deg: forward = +x, the back beam points to -x
  })
})

describe('classifyEdges', () => {
  it('uses the eval-map classes', () => {
    const tiles = [tile(0, 0, { N: true, S: true }), tile(1, 0, { N: true })]
    const walls = [[0, 0, 0, 1 | 2]] // found N (real) and E (not real)
    const out = classifyEdges(tiles, walls, [[0, 0, 0]], 0)
    const kind = (col: number, row: number, dir: string) => out.find((e) => e.col === col && e.row === row && e.dir === dir)?.kind
    expect(kind(0, 0, 'N')).toBe('mapped')
    expect(kind(0, 0, 'E')).toBe('false')
    expect(kind(0, 0, 'S')).toBe('missed')
    expect(out.find((e) => e.col === 1 && e.dir === 'N')).toBeUndefined() // real wall of an unvisited tile stays unknown
  })
})

describe('pushTrail', () => {
  it('samples by distance and caps the length', () => {
    let t: [number, number, number][] = []
    t = pushTrail(t, 0, 0, 0)
    t = pushTrail(t, 0.01, 0, 0)
    expect(t).toHaveLength(1)
    t = pushTrail(t, 0.05, 0, 0)
    expect(t).toHaveLength(2)
    for (let i = 0; i < 10; i++) t = pushTrail(t, 1 + i, 0, 0, 0.025, 5)
    expect(t).toHaveLength(5)
  })
})
