/**
 * Grid resize of a `MazeDoc`: add or remove whole rows/columns at any of the four edges.
 * Pure and self-contained (edit.ts calls it from the `resize` action). Everything inside the kept area stays as it is.
 * Adding opens the old outer wall towards the new line (except where a victim sits on it) and gives the new line outer
 * walls; removing closes the new perimeter so the rules validator (`perimeter.open`) stays quiet.
 */
import type { MazeDoc, Side, TileDoc } from './types'

export const MAX_GRID = 64
export const MIN_GRID = 1

const OPP: Record<Side, Side> = { N: 'S', S: 'N', E: 'W', W: 'E' }
const vertical = (s: Side) => s === 'N' || s === 'S'

/** What a removal throws away; empty when nothing but blank floor goes. */
export interface ResizeLoss {
  tiles: number
  walls: number
  victims: number
  obstacles: number
  ramps: number
  features: number
  startMoves: boolean
}
export const lossIsEmpty = (l: ResizeLoss): boolean =>
  !l.walls && !l.victims && !l.obstacles && !l.ramps && !l.features && !l.startMoves

const blank = (level: number, col: number, row: number): TileDoc => ({
  level, col, row, surface: 'standard',
  walls: { N: false, E: false, S: false, W: false },
  hazard_zone: false, debris: false, elevation_mm: null, speed_bump: null, obstacles: [], ramp: null, layer: null,
})

/** Line index (row for N/S, column for E/W) of a tile or victim, counted from the edge `side` inwards. */
function depth(doc: { cols: number; rows: number }, side: Side, t: { col: number; row: number }): number {
  if (side === 'N') return t.row
  if (side === 'S') return doc.rows - 1 - t.row
  if (side === 'W') return t.col
  return doc.cols - 1 - t.col
}

export const canResize = (doc: MazeDoc, side: Side, delta: number): boolean => {
  const n = (vertical(side) ? doc.rows : doc.cols) + delta
  return n >= MIN_GRID && n <= MAX_GRID
}

/** Loss of removing `count` lines at `side` (count >= 1). */
export function resizeLoss(doc: MazeDoc, side: Side, count: number): ResizeLoss {
  const loss: ResizeLoss = { tiles: 0, walls: 0, victims: 0, obstacles: 0, ramps: 0, features: 0, startMoves: false }
  const inward = OPP[side]
  const lateral: Side[] = vertical(side) ? ['E', 'W'] : ['N', 'S']
  for (const t of doc.tiles) {
    const d = depth(doc, side, t)
    if (d >= count) continue
    loss.tiles++
    // perimeter walls of the grid are rebuilt, not lost; only walls between tiles count
    for (const s of lateral) {
      const edge = s === 'W' ? t.col === 0 : s === 'E' ? t.col === doc.cols - 1 : s === 'N' ? t.row === 0 : t.row === doc.rows - 1
      if (t.walls[s] && !edge) loss.walls++
    }
    if (d < count - 1 && t.walls[inward]) loss.walls++
    loss.obstacles += t.obstacles.length
    if (t.surface === 'ramp') loss.ramps++
    else if (t.surface !== 'standard' || t.hazard_zone || t.debris || t.speed_bump) loss.features++
  }
  loss.victims = doc.victims.filter((v) => depth(doc, side, v) < count).length
  loss.startMoves = depth(doc, side, doc.start) < count
  return loss
}

/** Human list of a loss for the confirmation dialog. */
export function describeLoss(l: ResizeLoss): string {
  const p = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`
  const parts: string[] = []
  if (l.walls) parts.push(p(l.walls, 'wall'))
  if (l.victims) parts.push(p(l.victims, 'victim'))
  if (l.obstacles) parts.push(p(l.obstacles, 'obstacle'))
  if (l.ramps) parts.push(p(l.ramps, 'ramp tile'))
  if (l.features) parts.push(p(l.features, 'special tile'))
  if (l.startMoves) parts.push('the start tile (it moves to the nearest edge tile)')
  return parts.join(', ')
}

function addLine(doc: MazeDoc, side: Side): MazeDoc {
  const dc = side === 'W' ? 1 : 0
  const dr = side === 'N' ? 1 : 0
  const cols = doc.cols + (vertical(side) ? 0 : 1)
  const rows = doc.rows + (vertical(side) ? 1 : 0)
  const shift = <T extends { col: number; row: number }>(x: T): T => (dc || dr ? { ...x, col: x.col + dc, row: x.row + dr } : x)
  const inward = OPP[side]
  const count = vertical(side) ? doc.cols : doc.rows
  // new tile position and the old edge tile (already shifted) next to it
  const pos = (i: number) => {
    if (side === 'N') return { col: i, row: 0, nc: i, nr: 1 }
    if (side === 'S') return { col: i, row: rows - 1, nc: i, nr: rows - 2 }
    if (side === 'W') return { col: 0, row: i, nc: 1, nr: i }
    return { col: cols - 1, row: i, nc: cols - 2, nr: i }
  }
  const victims = doc.victims.map(shift)
  const tiles = doc.tiles.map(shift)
  const fresh: TileDoc[] = []
  for (let i = 0; i < count; i++) {
    const p = pos(i)
    const t = blank(0, p.col, p.row)
    t.walls = { N: p.row === 0, S: p.row === rows - 1, W: p.col === 0, E: p.col === cols - 1 }
    const oi = tiles.findIndex((o) => o.level === 0 && o.surface !== 'ramp' && o.col === p.nc && o.row === p.nr)
    const hasVictim = victims.some((v) => v.level === 0 && v.col === p.nc && v.row === p.nr && v.side === side)
    if (oi >= 0 && tiles[oi].walls[side] && !hasVictim) {
      t.walls[inward] = false
      tiles[oi] = { ...tiles[oi], walls: { ...tiles[oi].walls, [side]: false } }
    }
    fresh.push(t)
  }
  return { ...doc, cols, rows, start: shift(doc.start), tiles: [...tiles, ...fresh], victims }
}

function removeLine(doc: MazeDoc, side: Side): MazeDoc {
  const dc = side === 'W' ? -1 : 0
  const dr = side === 'N' ? -1 : 0
  const cols = doc.cols - (vertical(side) ? 0 : 1)
  const rows = doc.rows - (vertical(side) ? 1 : 0)
  const keep = <T extends { col: number; row: number }>(x: T) => depth(doc, side, x) >= 1
  const shift = <T extends { col: number; row: number }>(x: T): T => (dc || dr ? { ...x, col: x.col + dc, row: x.row + dr } : x)
  const tiles = doc.tiles
    .filter(keep)
    .map(shift)
    .map((t) =>
      depth({ cols, rows }, side, t) === 0 && t.surface !== 'ramp' && !t.walls[side] ? { ...t, walls: { ...t.walls, [side]: true } } : t,
    )
  const start = shift({ ...doc.start })
  start.col = Math.min(cols - 1, Math.max(0, start.col))
  start.row = Math.min(rows - 1, Math.max(0, start.row))
  return { ...doc, cols, rows, tiles, victims: doc.victims.filter(keep).map(shift), start }
}

/** Add (`delta > 0`) or remove (`delta < 0`) |delta| lines at `side`. Returns `doc` itself when the size would leave 1..64. */
export function resizeDoc(doc: MazeDoc, side: Side, delta: number): MazeDoc {
  if (!delta || !canResize(doc, side, delta)) return doc
  let d = doc
  for (let i = 0; i < Math.abs(delta); i++) d = delta > 0 ? addLine(d, side) : removeLine(d, side)
  return d
}
