/** Canvas coordinate -> maze hit-testing (tile, nearest wall edge, victim markers). Pure; tests use plain numbers. */
import { screenToTile, type View } from '../arena/map/draw'
import { wallFraction } from './edit'
import type { Edge, Side, VictimDoc } from './types'

export interface GridSize {
  cols: number
  rows: number
}

export interface Hit {
  /** Pointer is over the grid. */
  inside: boolean
  col: number
  row: number
  /** Position inside the tile, 0..1. */
  fx: number
  fy: number
  /** The tile side closest to the pointer (where a victim would go). */
  side: Side
  /** Wall edge when the pointer is within the edge band, else null (tile interior). */
  edge: Edge | null
}

/** Half-width of the wall-edge band as a fraction of a tile: about 12 px, between 18 % and 40 %. */
export function edgeBand(scale: number): number {
  return Math.min(0.4, Math.max(0.18, 12 / scale))
}

export function hitTest(view: View, grid: GridSize, px: number, py: number): Hit {
  const [gx, gy] = screenToTile(view, px, py)
  const col = Math.floor(gx)
  const row = Math.floor(gy)
  const fx = gx - col
  const fy = gy - row
  const inside = col >= 0 && row >= 0 && col < grid.cols && row < grid.rows
  const dN = fy
  const dS = 1 - fy
  const dW = fx
  const dE = 1 - fx
  const m = Math.min(dN, dS, dW, dE)
  const side: Side = m === dN ? 'N' : m === dS ? 'S' : m === dW ? 'W' : 'E'
  let edge: Edge | null = null
  // The edge band may reach half a tile outside the grid so the outer walls are easy to hit.
  const near = col >= -1 && row >= -1 && col <= grid.cols && row <= grid.rows
  if (near && m <= edgeBand(view.scale)) {
    const dh = Math.min(dN, dS)
    const dv = Math.min(dW, dE)
    const cand: Edge = dh <= dv ? { o: 'h', col, row: fy < 0.5 ? row : row + 1 } : { o: 'v', col: fx < 0.5 ? col : col + 1, row }
    const ok = cand.o === 'h' ? cand.col >= 0 && cand.col < grid.cols && cand.row >= 0 && cand.row <= grid.rows : cand.row >= 0 && cand.row < grid.rows && cand.col >= 0 && cand.col <= grid.cols
    if (ok) edge = cand
  }
  return { inside, col, row, fx, fy, side, edge }
}

/** Fraction along the wall of `side` for the pointer position in a hit tile, snapped to 0.05 and kept off the corners. */
export function victimFraction(hit: Pick<Hit, 'fx' | 'fy'>, side: Side): number {
  const f = wallFraction(side, hit.fx, hit.fy)
  return Math.round(Math.min(0.85, Math.max(0.15, f)) * 20) / 20
}

/** Screen position of a victim marker: on its wall, nudged `inset` px into the tile. */
export function victimPoint(view: View, v: Pick<VictimDoc, 'col' | 'row' | 'side' | 'wall_pos'>, inset?: number): [number, number] {
  const s = view.scale
  const x0 = view.ox + v.col * s
  const y0 = view.oy + v.row * s
  const f = v.wall_pos.x
  const k = inset ?? Math.min(14, s * 0.16)
  if (v.side === 'N') return [x0 + f * s, y0 + k]
  if (v.side === 'S') return [x0 + (1 - f) * s, y0 + s - k]
  if (v.side === 'E') return [x0 + s - k, y0 + f * s]
  return [x0 + k, y0 + (1 - f) * s]
}

/** Topmost victim marker within `radius` px of the pointer on `level`. */
export function victimAt(view: View, victims: VictimDoc[], level: number, px: number, py: number, radius = 11): VictimDoc | undefined {
  let best: VictimDoc | undefined
  let bd = radius * radius
  for (const v of victims) {
    if (v.level !== level) continue
    const [x, y] = victimPoint(view, v)
    const d = (x - px) ** 2 + (y - py) ** 2
    if (d <= bd) {
      bd = d
      best = v
    }
  }
  return best
}

/** Points along a pointer segment every `step` px, so a fast drag cannot skip tiles or edges. */
export function sampleSegment(a: [number, number], b: [number, number], step: number): [number, number][] {
  const dx = b[0] - a[0]
  const dy = b[1] - a[1]
  const n = Math.max(1, Math.ceil(Math.hypot(dx, dy) / step))
  const out: [number, number][] = []
  for (let i = 1; i <= n; i++) out.push([a[0] + (dx * i) / n, a[1] + (dy * i) / n])
  return out
}

/** Inclusive tile rectangle between two corner cells. */
export function rectCells(a: { col: number; row: number }, b: { col: number; row: number }, grid: GridSize): { col: number; row: number }[] {
  const c0 = Math.max(0, Math.min(a.col, b.col))
  const c1 = Math.min(grid.cols - 1, Math.max(a.col, b.col))
  const r0 = Math.max(0, Math.min(a.row, b.row))
  const r1 = Math.min(grid.rows - 1, Math.max(a.row, b.row))
  const out: { col: number; row: number }[] = []
  for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) out.push({ col: c, row: r })
  return out
}
