/** Pure geometry of the eval SLAM map: which wall segment is drawn in which class. No React, no colours. */
import type { components } from '../../../api/client'

export type EvalMapData = components['schemas']['EvalMap']

export type Side = 'north' | 'south' | 'east' | 'west'

/**
 * Wall classes (each has its own line style, so the map reads without colour):
 * - `mapped`:  real wall that the ToF sensors found (thick, solid)
 * - `false`:   ToF wall that is not in the maze (thick, dotted)
 * - `missed`:  real wall in a tile the robot visited but never saw (thin, dashed)
 * - `unknown`: real wall in a tile the robot has not reached yet (thin, solid, faint)
 */
export type WallKind = 'mapped' | 'false' | 'missed' | 'unknown'

export interface Segment {
  x1: number
  y1: number
  x2: number
  y2: number
  kind: WallKind
}

const SIDES: Side[] = ['north', 'east', 'south', 'west']
const OPPOSITE: Record<Side, Side> = { north: 'south', south: 'north', east: 'west', west: 'east' }
const STEP: Record<Side, [number, number]> = { north: [0, -1], south: [0, 1], east: [1, 0], west: [-1, 0] }

const key = (c: number, r: number, f: number) => `${c},${r},${f}`

const has = (walls: Record<string, string[]>, c: number, r: number, f: number, side: Side): boolean =>
  (walls[key(c, r, f)] ?? []).includes(side)

/** A wall belongs to the tile edge, so the same physical wall can be listed from both neighbours. */
function hasEdge(walls: Record<string, string[]>, c: number, r: number, f: number, side: Side): boolean {
  if (has(walls, c, r, f, side)) return true
  const [dc, dr] = STEP[side]
  return has(walls, c + dc, r + dr, f, OPPOSITE[side])
}

function edge(c: number, r: number, side: Side): [number, number, number, number] {
  switch (side) {
    case 'north':
      return [c, r, c + 1, r]
    case 'south':
      return [c, r + 1, c + 1, r + 1]
    case 'west':
      return [c, r, c, r + 1]
    case 'east':
      return [c + 1, r, c + 1, r + 1]
  }
}

/** Segments of one floor in tile units (1 = one tile), each physical edge once, in the strongest class. */
export function wallSegments(m: EvalMapData, floor: number): Segment[] {
  const visited = new Set(m.visited.filter((v) => v[2] === floor).map((v) => key(v[0], v[1], v[2])))
  const tiles = new Set<string>()
  for (const k of [...Object.keys(m.gt_walls), ...Object.keys(m.tof_walls)]) {
    const [c, r, f] = k.split(',').map(Number)
    if (f === floor) tiles.add(key(c, r, f))
  }
  const seen = new Set<string>()
  const out: Segment[] = []
  for (const k of tiles) {
    const [c, r, f] = k.split(',').map(Number)
    for (const side of SIDES) {
      const gt = hasEdge(m.gt_walls, c, r, f, side)
      const tof = hasEdge(m.tof_walls, c, r, f, side)
      if (!gt && !tof) continue
      const [x1, y1, x2, y2] = edge(c, r, side)
      const id = `${x1},${y1},${x2},${y2}`
      if (seen.has(id)) continue
      seen.add(id)
      const [dc, dr] = STEP[side]
      const sawIt = visited.has(k) || visited.has(key(c + dc, r + dr, f))
      const kind: WallKind = gt && tof ? 'mapped' : tof ? 'false' : sawIt ? 'missed' : 'unknown'
      out.push({ x1, y1, x2, y2, kind })
    }
  }
  return out
}

export interface TileInfo {
  col: number
  row: number
  floor: number
  gt: string[]
  tof: string[]
  visited: boolean
}

export function tileInfo(m: EvalMapData, col: number, row: number, floor: number): TileInfo {
  return {
    col,
    row,
    floor,
    gt: [...(m.gt_walls[key(col, row, floor)] ?? [])].sort(),
    tof: [...(m.tof_walls[key(col, row, floor)] ?? [])].sort(),
    visited: m.visited.some((v) => v[0] === col && v[1] === row && v[2] === floor),
  }
}

/** SVG rotation (degrees, clockwise, 0 = pointing up) of a robot with the given yaw; forward is (sin yaw, cos yaw) in (x, z). */
export const headingDeg = (yawRad: number): number => 180 - (yawRad * 180) / Math.PI

export interface WallCounts {
  mapped: number
  false: number
  missed: number
  unknown: number
}

export function countWalls(segs: readonly Segment[]): WallCounts {
  const c: WallCounts = { mapped: 0, false: 0, missed: 0, unknown: 0 }
  for (const s of segs) c[s.kind] += 1
  return c
}
