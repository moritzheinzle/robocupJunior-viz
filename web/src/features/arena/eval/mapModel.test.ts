import { describe, expect, it } from 'vitest'
import { countWalls, headingDeg, tileInfo, wallSegments, type EvalMapData } from './mapModel'

const base: EvalMapData = {
  run_id: 'r',
  job_id: 'j',
  combo: 'c',
  slug: 'c',
  final: true,
  cols: 3,
  rows: 2,
  floors: 1,
  tile_size_m: 0.3,
  sim_time_s: 10,
  coverage_pct: 50,
  visited: [[0, 0, 0]],
  gt_walls: { '0,0,0': ['north', 'west', 'east'], '1,0,0': ['north', 'west'], '2,1,0': ['south'] },
  tof_walls: { '0,0,0': ['north', 'south'], '1,0,0': ['west'] },
  victims_gt: [],
  victims_mapped: [],
  path: [],
  robot: null,
}

const kinds = (m: EvalMapData) => Object.fromEntries(wallSegments(m, 0).map((s) => [`${s.x1},${s.y1},${s.x2},${s.y2}`, s.kind]))

describe('wallSegments', () => {
  const k = kinds(base)
  it('mapped when the real wall was found', () => {
    expect(k['0,0,1,0']).toBe('mapped') // tile 0,0 north
  })
  it('false when ToF reports a wall the maze does not have', () => {
    expect(k['0,1,1,1']).toBe('false') // tile 0,0 south
  })
  it('missed when the tile was visited but the wall never found', () => {
    expect(k['0,0,0,1']).toBe('missed') // tile 0,0 west
  })
  it('unknown in tiles the robot has not reached', () => {
    expect(k['2,2,3,2']).toBe('unknown') // tile 2,1 south
    expect(k['1,0,1,1']).toBe('mapped') // shared edge: east of 0,0 (gt) matches west of 1,0 (tof)
  })
  it('lists a shared edge once', () => {
    expect(wallSegments(base, 0).filter((s) => `${s.x1},${s.y1},${s.x2},${s.y2}` === '1,0,1,1')).toHaveLength(1)
  })
  it('counts classes', () => {
    expect(countWalls(wallSegments(base, 0))).toEqual({ mapped: 2, false: 1, missed: 1, unknown: 2 })
  })
  it('other floors are separate', () => {
    expect(wallSegments(base, 1)).toEqual([])
  })
})

describe('tileInfo / heading', () => {
  it('reports sorted real and ToF walls', () => {
    expect(tileInfo(base, 0, 0, 0)).toEqual({ col: 0, row: 0, floor: 0, gt: ['east', 'north', 'west'], tof: ['north', 'south'], visited: true })
    expect(tileInfo(base, 2, 1, 0).visited).toBe(false)
  })
  it('heading: yaw 0 faces +z (down on screen)', () => {
    expect(headingDeg(0)).toBeCloseTo(180)
    expect(headingDeg(Math.PI)).toBeCloseTo(0)
  })
})
