/** Pure helpers of the 2D SLAM overlay: ToF beam geometry and wall classes shared with the eval map. */
import { DIRS, WALL_BIT, type Dir, type MapTile } from './model'

export type SensorGroup = 'front' | 'left' | 'right' | 'back'

/** Mount (chassis-local: left = +side, forward = +fwd, metres) and beam angle of the seven ToF sensors. */
export const TOF_MOUNTS: { key: string; group: SensorGroup; ang: number; side: number; fwd: number }[] = [
  { key: 'front_left', group: 'front', ang: 0, side: 0.04, fwd: 0.072 },
  { key: 'front_right', group: 'front', ang: 0, side: -0.04, fwd: 0.072 },
  { key: 'left_front', group: 'left', ang: Math.PI / 2, side: 0.072, fwd: 0.048 },
  { key: 'left_rear', group: 'left', ang: Math.PI / 2, side: 0.072, fwd: -0.048 },
  { key: 'right_front', group: 'right', ang: -Math.PI / 2, side: -0.072, fwd: 0.048 },
  { key: 'right_rear', group: 'right', ang: -Math.PI / 2, side: -0.072, fwd: -0.048 },
  { key: 'back', group: 'back', ang: Math.PI, side: 0, fwd: -0.072 },
]
export const TOF_MAX_M = 0.8
export const TOF_WARN_M = 0.16

export interface TofRay {
  key: string
  group: SensorGroup
  /** World metres (x east, z south). */
  x0: number
  z0: number
  x1: number
  z1: number
  dist: number
  hit: boolean
  warn: boolean
}

/** World-space beams for the robot pose (`yawDeg` as in `arena.state`) and the readings in metres. */
export function tofRays(x: number, z: number, yawDeg: number, tof: Record<string, number>): TofRay[] {
  const yaw = (yawDeg * Math.PI) / 180
  const sy = Math.sin(yaw)
  const cy = Math.cos(yaw)
  const out: TofRay[] = []
  for (const m of TOF_MOUNTS) {
    const dist = tof[m.key]
    if (typeof dist !== 'number') continue
    const x0 = x + m.side * cy + m.fwd * sy
    const z0 = z - m.side * sy + m.fwd * cy
    const a = yaw + m.ang
    out.push({
      key: m.key,
      group: m.group,
      x0,
      z0,
      x1: x0 + Math.sin(a) * dist,
      z1: z0 + Math.cos(a) * dist,
      dist,
      hit: dist < TOF_MAX_M - 0.01,
      warn: dist < TOF_WARN_M,
    })
  }
  return out
}

export type WallClass = 'mapped' | 'false' | 'missed'
export interface ClassedEdge {
  col: number
  row: number
  dir: Dir
  kind: WallClass
}

export const edgeId = (c: number, r: number, d: Dir) => (d === 'N' ? `h${c},${r}` : d === 'S' ? `h${c},${r + 1}` : d === 'W' ? `v${c},${r}` : `v${c + 1},${r}`)

/**
 * Eval-map wall classes for the live map: found and real = mapped, found but not real = false, real but not found
 * on a visited tile = missed. Edges shared by two tiles are reported once; real walls nobody checked yet are omitted.
 */
export function classifyEdges(
  tiles: MapTile[],
  walls: number[][],
  visited: number[][],
  floor: number,
): ClassedEdge[] {
  const found = new Set<string>()
  const foundList: { c: number; r: number; d: Dir }[] = []
  for (const [c, r, f, mask] of walls) {
    if (f !== floor) continue
    for (const d of DIRS) {
      if (!(mask & WALL_BIT[d])) continue
      const id = edgeId(c, r, d)
      if (found.has(id)) continue
      found.add(id)
      foundList.push({ c, r, d })
    }
  }
  const real = new Set<string>()
  for (const t of tiles) for (const d of DIRS) if (t.walls[d]) real.add(edgeId(t.col, t.row, d))
  const seen = new Set(visited.filter((v) => v[2] === floor).map((v) => `${v[0]},${v[1]}`))
  const out: ClassedEdge[] = foundList.map(({ c, r, d }) => ({ col: c, row: r, dir: d, kind: real.has(edgeId(c, r, d)) ? 'mapped' : 'false' }))
  const done = new Set<string>(found)
  for (const t of tiles) {
    if (!seen.has(`${t.col},${t.row}`)) continue
    for (const d of DIRS) {
      const id = edgeId(t.col, t.row, d)
      if (!t.walls[d] && !real.has(id)) continue
      if (done.has(id)) continue
      done.add(id)
      out.push({ col: t.col, row: t.row, dir: d, kind: 'missed' })
    }
  }
  return out
}

/** Appends a pose sample to a trail when it moved at least `minM`; keeps the newest `max` samples. */
export function pushTrail(trail: [number, number, number][], x: number, z: number, floor: number, minM = 0.025, max = 600): [number, number, number][] {
  const last = trail[trail.length - 1]
  if (last && last[2] === floor && Math.hypot(x - last[0], z - last[1]) < minM) return trail
  const next = trail.length >= max ? trail.slice(trail.length - max + 1) : trail.slice()
  next.push([x, z, floor])
  return next
}
