/**
 * Pure edit model of the maze editor: `applyAction(doc, action)` returns a new document (structural sharing) or the
 * very same reference when the action changes nothing, so callers can use reference equality for dirty/no-op checks.
 * Mirrors the rules of the 2027 document: one flat tile list per level, walls per side on both neighbours,
 * victims stuck to an existing wall, ramps as `surface: 'ramp'` tiles with a direction.
 */
import {
  OPPOSITE,
  SIDE_DELTA,
  SIDES,
  type Cell,
  type Edge,
  type MazeDoc,
  type ObstacleDoc,
  type Side,
  type SpeedBumpDoc,
  type Surface,
  type TileDoc,
  type VictimDoc,
} from './types'
import { resizeDoc } from './resize'

export type TileFlag = 'hazard_zone' | 'debris'

export type Action =
  | { type: 'setEdge'; level: number; edge: Edge; value: boolean }
  | { type: 'toggleWall'; level: number; col: number; row: number; side: Side }
  | { type: 'paint'; level: number; cells: Cell[]; surface: Exclude<Surface, 'ramp'> }
  | { type: 'setCheckpoint'; level: number; cells: Cell[]; on: boolean }
  | { type: 'ramp'; level: number; col: number; row: number; direction: Side }
  | { type: 'clearTiles'; level: number; cells: Cell[] }
  | { type: 'eraseTiles'; level: number; cells: Cell[] }
  | { type: 'setTileFlag'; level: number; cells: Cell[]; flag: TileFlag; value: boolean }
  | { type: 'setBump'; level: number; cells: Cell[]; bump: SpeedBumpDoc | null }
  | { type: 'addObstacle'; level: number; col: number; row: number; obstacle: ObstacleDoc }
  | { type: 'removeObstacle'; level: number; col: number; row: number; index: number }
  | { type: 'setStart'; col: number; row: number; heading_deg?: number }
  | { type: 'addVictim'; victim: VictimDoc }
  | { type: 'moveVictim'; id: string; level: number; col: number; row: number; side: Side; x: number }
  | { type: 'updateVictim'; id: string; patch: Partial<Omit<VictimDoc, 'id'>> }
  | { type: 'removeVictim'; id: string }
  | { type: 'addLevel' }
  | { type: 'removeLevel'; level: number }
  | { type: 'rename'; name: string }
  | { type: 'resize'; side: Side; delta: number }
  | { type: 'updateRamp'; level: number; col: number; row: number; direction?: Side; end_elevation_mm?: number }
  | { type: 'removeRamp'; level: number; col: number; row: number }
  | { type: 'moveRamp'; level: number; col: number; row: number; toCol: number; toRow: number }

// -- tile index ----------------------------------------------------------------------------------------------------

const key = (level: number, col: number, row: number) => `${level}|${col},${row}`
const indexCache = new WeakMap<MazeDoc, Map<string, number[]>>()

function indexOf(doc: MazeDoc): Map<string, number[]> {
  let idx = indexCache.get(doc)
  if (!idx) {
    idx = new Map()
    doc.tiles.forEach((t, i) => {
      const k = key(t.level, t.col, t.row)
      const l = idx!.get(k)
      if (l) l.push(i)
      else idx!.set(k, [i])
    })
    indexCache.set(doc, idx)
  }
  return idx
}

/** Positions in `doc.tiles` of every tile at (level, col, row): the ground tile and an overlapping ramp. */
export const tileIndices = (doc: MazeDoc, level: number, col: number, row: number): number[] =>
  indexOf(doc).get(key(level, col, row)) ?? []

/** The tile at (level, col, row); a ground tile wins over an overlapping ramp. */
export function tileAt(doc: MazeDoc, level: number, col: number, row: number): TileDoc | undefined {
  const ids = tileIndices(doc, level, col, row)
  if (!ids.length) return undefined
  return doc.tiles[ids.find((i) => doc.tiles[i].surface !== 'ramp') ?? ids[0]]
}

export const inBounds = (doc: MazeDoc, col: number, row: number): boolean =>
  col >= 0 && row >= 0 && col < doc.cols && row < doc.rows

export const levelElevation = (doc: MazeDoc, level: number): number =>
  doc.levels.find((l) => l.level === level)?.elevation_mm ?? 0

export const levelList = (doc: MazeDoc): number[] => {
  const s = new Set<number>(doc.levels.map((l) => l.level))
  for (const t of doc.tiles) s.add(t.level)
  if (!s.size) s.add(0)
  return [...s].sort((a, b) => a - b)
}

export function newTile(level: number, col: number, row: number, surface: Surface = 'standard'): TileDoc {
  return {
    level, col, row, surface,
    walls: { N: false, E: false, S: false, W: false },
    hazard_zone: false, debris: false, elevation_mm: null, speed_bump: null, obstacles: [], ramp: null, layer: null,
  }
}

// -- walls ---------------------------------------------------------------------------------------------------------

/** The two (tile, side) pairs an edge consists of. */
export function edgeSides(e: Edge): { col: number; row: number; side: Side }[] {
  return e.o === 'h'
    ? [{ col: e.col, row: e.row, side: 'N' }, { col: e.col, row: e.row - 1, side: 'S' }]
    : [{ col: e.col, row: e.row, side: 'W' }, { col: e.col - 1, row: e.row, side: 'E' }]
}

/** The edge on `side` of tile (col,row). */
export function sideEdge(col: number, row: number, side: Side): Edge {
  if (side === 'N') return { o: 'h', col, row }
  if (side === 'S') return { o: 'h', col, row: row + 1 }
  if (side === 'W') return { o: 'v', col, row }
  return { o: 'v', col: col + 1, row }
}

export function hasWall(doc: MazeDoc, level: number, e: Edge): boolean {
  return edgeSides(e).some(({ col, row, side }) => {
    const t = tileAt(doc, level, col, row)
    return !!t && t.walls[side]
  })
}

function sameCell(a: Cell, b: Cell) {
  return a.col === b.col && a.row === b.row
}

export const edgeEq = (a: Edge | null | undefined, b: Edge | null | undefined): boolean =>
  !!a && !!b && a.o === b.o && a.col === b.col && a.row === b.row

// -- helpers -------------------------------------------------------------------------------------------------------

/** Mutable working copy of the tile list; `done()` returns the original doc when nothing changed. */
class Draft {
  readonly doc: MazeDoc
  tiles: TileDoc[]
  changed = false
  constructor(doc: MazeDoc) {
    this.doc = doc
    this.tiles = doc.tiles
  }
  private own(): void {
    if (this.tiles === this.doc.tiles) this.tiles = this.doc.tiles.slice()
  }
  set(i: number, t: TileDoc): void {
    this.own()
    this.tiles[i] = t
    this.changed = true
  }
  add(t: TileDoc): void {
    this.own()
    this.tiles.push(t)
    this.changed = true
  }
}

function dedupeCells(cells: Cell[]): Cell[] {
  const seen = new Set<string>()
  return cells.filter((c) => {
    const k = `${c.col},${c.row}`
    if (seen.has(k)) return false
    seen.add(k)
    return true
  })
}

/** Apply `fn` to the main tile of every cell, creating missing tiles when `create` is set. */
function mapCells(
  doc: MazeDoc,
  level: number,
  cells: Cell[],
  fn: (t: TileDoc) => TileDoc,
  create: boolean,
): MazeDoc {
  const d = new Draft(doc)
  for (const c of dedupeCells(cells)) {
    if (!inBounds(doc, c.col, c.row)) continue
    const ids = tileIndices(doc, level, c.col, c.row)
    if (!ids.length) {
      if (!create) continue
      const made = fn(newTile(level, c.col, c.row))
      d.add(made)
      continue
    }
    const i = ids.find((k) => doc.tiles[k].surface !== 'ramp') ?? ids[0]
    const cur = doc.tiles[i]
    const next = fn(cur)
    if (next !== cur) d.set(i, next)
  }
  return d.changed ? { ...doc, tiles: d.tiles } : doc
}

function isVictimWallOk(doc: MazeDoc, level: number, col: number, row: number, side: Side): boolean {
  const t = tileAt(doc, level, col, row)
  return !!t && t.walls[side]
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v))

// -- reducer -------------------------------------------------------------------------------------------------------

function setEdge(doc: MazeDoc, level: number, edge: Edge, value: boolean): MazeDoc {
  const d = new Draft(doc)
  const orphan: { col: number; row: number; side: Side }[] = []
  for (const { col, row, side } of edgeSides(edge)) {
    for (const i of tileIndices(doc, level, col, row)) {
      const t = doc.tiles[i]
      if (t.walls[side] === value) continue
      d.set(i, { ...t, walls: { ...t.walls, [side]: value } })
      if (!value) orphan.push({ col, row, side })
    }
  }
  if (!d.changed) return doc
  let victims = doc.victims
  if (orphan.length) {
    victims = victims.filter(
      (v) => !(v.level === level && orphan.some((o) => o.col === v.col && o.row === v.row && o.side === v.side)),
    )
  }
  return { ...doc, tiles: d.tiles, victims }
}

function rampIndex(doc: MazeDoc, level: number, col: number, row: number): number {
  return tileIndices(doc, level, col, row).find((i) => doc.tiles[i].surface === 'ramp') ?? -1
}

export function applyAction(doc: MazeDoc, a: Action): MazeDoc {
  switch (a.type) {
    case 'setEdge':
      return setEdge(doc, a.level, a.edge, a.value)

    case 'toggleWall': {
      const e = sideEdge(a.col, a.row, a.side)
      return setEdge(doc, a.level, e, !hasWall(doc, a.level, e))
    }

    case 'paint':
      return mapCells(
        doc, a.level, a.cells,
        (t) =>
          t.surface === a.surface && !t.ramp
            ? t
            : { ...t, surface: a.surface, ramp: null, layer: null, elevation_mm: t.surface === 'ramp' ? null : t.elevation_mm },
        true,
      )

    case 'setCheckpoint':
      return mapCells(
        doc, a.level, a.cells,
        (t) => {
          if (a.on) return t.surface === 'silver' ? t : { ...t, surface: 'silver', ramp: null, layer: null }
          return t.surface === 'silver' ? { ...t, surface: 'standard' } : t
        },
        a.on,
      )

    case 'ramp': {
      if (!inBounds(doc, a.col, a.row)) return doc
      const lvl = levelElevation(doc, a.level)
      const upper = doc.levels.find((l) => l.level === a.level + 1)
      const end = upper ? upper.elevation_mm : lvl + doc.settings.ramp_elevation_mm
      return mapCells(
        doc, a.level, [a],
        (t) =>
          t.surface === 'ramp' && t.ramp?.direction === a.direction
            ? t
            : {
                ...t, surface: 'ramp', elevation_mm: lvl, layer: null,
                ramp: { direction: a.direction, end_elevation_mm: end },
              },
        true,
      )
    }

    case 'clearTiles':
      return mapCells(
        doc, a.level, a.cells,
        (t) =>
          t.surface === 'standard' && !t.hazard_zone && !t.debris && !t.speed_bump && !t.obstacles.length && !t.ramp
            ? t
            : { ...t, surface: 'standard', hazard_zone: false, debris: false, speed_bump: null, obstacles: [], ramp: null, layer: null, elevation_mm: null },
        false,
      )

    case 'eraseTiles': {
      const gone = dedupeCells(a.cells).filter((c) => tileIndices(doc, a.level, c.col, c.row).length > 0)
      if (!gone.length) return doc
      const has = (t: { level: number; col: number; row: number }) => t.level === a.level && gone.some((c) => sameCell(c, t))
      return { ...doc, tiles: doc.tiles.filter((t) => !has(t)), victims: doc.victims.filter((v) => !has(v)) }
    }

    case 'setTileFlag':
      return mapCells(doc, a.level, a.cells, (t) => (t[a.flag] === a.value ? t : { ...t, [a.flag]: a.value }), false)

    case 'setBump':
      return mapCells(
        doc, a.level, a.cells,
        (t) => (t.speed_bump === a.bump || (!t.speed_bump && !a.bump) ? t : { ...t, speed_bump: a.bump }),
        false,
      )

    case 'addObstacle':
      return mapCells(doc, a.level, [a], (t) => ({ ...t, obstacles: [...t.obstacles, a.obstacle] }), false)

    case 'removeObstacle':
      return mapCells(
        doc, a.level, [a],
        (t) => (a.index < 0 || a.index >= t.obstacles.length ? t : { ...t, obstacles: t.obstacles.filter((_, i) => i !== a.index) }),
        false,
      )

    case 'setStart': {
      if (!inBounds(doc, a.col, a.row)) return doc
      const heading = a.heading_deg ?? doc.start.heading_deg
      if (doc.start.col === a.col && doc.start.row === a.row && doc.start.heading_deg === heading) return doc
      return { ...doc, start: { ...doc.start, col: a.col, row: a.row, heading_deg: heading } }
    }

    case 'addVictim': {
      const v = a.victim
      if (!isVictimWallOk(doc, v.level, v.col, v.row, v.side) || doc.victims.some((o) => o.id === v.id)) return doc
      return { ...doc, victims: [...doc.victims, v] }
    }

    case 'moveVictim': {
      const cur = doc.victims.find((v) => v.id === a.id)
      if (!cur || !isVictimWallOk(doc, a.level, a.col, a.row, a.side)) return doc
      const x = clamp01(a.x)
      if (cur.level === a.level && cur.col === a.col && cur.row === a.row && cur.side === a.side && cur.wall_pos.x === x) return doc
      const next: VictimDoc = { ...cur, level: a.level, col: a.col, row: a.row, side: a.side, wall_pos: { ...cur.wall_pos, x } }
      return { ...doc, victims: doc.victims.map((v) => (v.id === a.id ? next : v)) }
    }

    case 'updateVictim': {
      const cur = doc.victims.find((v) => v.id === a.id)
      if (!cur) return doc
      const next = { ...cur, ...a.patch }
      const same = (Object.keys(a.patch) as (keyof VictimDoc)[]).every((k) => cur[k] === next[k])
      return same ? doc : { ...doc, victims: doc.victims.map((v) => (v.id === a.id ? next : v)) }
    }

    case 'removeVictim':
      return doc.victims.some((v) => v.id === a.id) ? { ...doc, victims: doc.victims.filter((v) => v.id !== a.id) } : doc

    case 'addLevel': {
      const levels = levelList(doc)
      const top = levels[levels.length - 1]
      const known = new Map(doc.levels.map((l) => [l.level, l]))
      const withAll = levels.map((l) => known.get(l) ?? { level: l, elevation_mm: 0 })
      const topElev = withAll[withAll.length - 1]?.elevation_mm ?? 0
      return { ...doc, levels: [...withAll, { level: top + 1, elevation_mm: topElev + doc.settings.ramp_elevation_mm }] }
    }

    case 'removeLevel': {
      const levels = levelList(doc)
      if (a.level <= 0 || a.level !== levels[levels.length - 1]) return doc
      return {
        ...doc,
        levels: doc.levels.filter((l) => l.level !== a.level),
        tiles: doc.tiles.filter((t) => t.level !== a.level),
        victims: doc.victims.filter((v) => v.level !== a.level),
      }
    }

    case 'resize':
      return resizeDoc(doc, a.side, a.delta)

    case 'updateRamp': {
      const i = rampIndex(doc, a.level, a.col, a.row)
      if (i < 0 || !doc.tiles[i].ramp) return doc
      const t = doc.tiles[i]
      const ramp = {
        direction: a.direction ?? t.ramp!.direction,
        end_elevation_mm: a.end_elevation_mm ?? t.ramp!.end_elevation_mm,
      }
      if (ramp.direction === t.ramp!.direction && ramp.end_elevation_mm === t.ramp!.end_elevation_mm) return doc
      return { ...doc, tiles: doc.tiles.map((x, k) => (k === i ? { ...t, ramp } : x)) }
    }

    case 'removeRamp': {
      const i = rampIndex(doc, a.level, a.col, a.row)
      if (i < 0) return doc
      if (tileIndices(doc, a.level, a.col, a.row).length > 1) return { ...doc, tiles: doc.tiles.filter((_, k) => k !== i) }
      const flat = { ...doc.tiles[i], surface: 'standard' as const, ramp: null, layer: null, elevation_mm: null }
      return { ...doc, tiles: doc.tiles.map((x, k) => (k === i ? flat : x)) }
    }

    case 'moveRamp': {
      const i = rampIndex(doc, a.level, a.col, a.row)
      if (i < 0 || !inBounds(doc, a.toCol, a.toRow) || (a.toCol === a.col && a.toRow === a.row)) return doc
      if (tileIndices(doc, a.level, a.toCol, a.toRow).some((k) => doc.tiles[k].surface === 'ramp')) return doc
      const moved = { ...doc.tiles[i], col: a.toCol, row: a.toRow, layer: null }
      const tiles = doc.tiles.map((x, k) => (k === i ? moved : x))
      const left = tileIndices(doc, a.level, a.col, a.row).length > 1
      return { ...doc, tiles, victims: left ? doc.victims : doc.victims.filter((v) => !(v.level === a.level && v.col === a.col && v.row === a.row)) }
    }

    case 'rename':
      return doc.name === a.name ? doc : { ...doc, name: a.name }
  }
}

// -- victim / feature factories -------------------------------------------------------------------------------------

export function nextVictimId(doc: MazeDoc): string {
  let n = doc.victims.length + 1
  const ids = new Set(doc.victims.map((v) => v.id))
  while (ids.has(`v-edit-${n}`)) n++
  return `v-edit-${n}`
}

/** Fraction along a wall (0 = left, 1 = right, seen from inside the tile) for a point at (fx, fy) inside the tile. */
export function wallFraction(side: Side, fx: number, fy: number): number {
  if (side === 'N') return fx
  if (side === 'E') return fy
  if (side === 'S') return 1 - fx
  return 1 - fy
}

export const defaultObstacle = (x = 0.5, y = 0.5, shape: ObstacleDoc['shape'] = 'cylinder'): ObstacleDoc => ({
  shape, x, y, radius_mm: 35, width_mm: 60, depth_mm: 60, height_mm: 150,
})

export const defaultBump = (orientation: SpeedBumpDoc['orientation'] = 'E-W'): SpeedBumpDoc => ({ height_mm: 15, orientation })

/** Which tiles a victim sits on, for the validator's "(col,row,side)" language. */
export function victimsOn(doc: MazeDoc, level: number, col: number, row: number, side?: Side): VictimDoc[] {
  return doc.victims.filter((v) => v.level === level && v.col === col && v.row === row && (!side || v.side === side))
}

export { OPPOSITE, SIDE_DELTA, SIDES }

/** A blank maze with an outer wall on level 0, for "New maze". */
export function blankDoc(cols = 8, rows = 8, name = 'New maze'): MazeDoc {
  const tiles: TileDoc[] = []
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const t = newTile(0, c, r)
      t.walls = { N: r === 0, S: r === rows - 1, W: c === 0, E: c === cols - 1 }
      tiles.push(t)
    }
  }
  return {
    format: 'rcj-maze-doc/1', name,
    settings: { tile_size_mm: 300, wall_height_mm: 150, wall_thickness_mm: 20, ceiling_clearance_mm: 250, ramp_elevation_mm: 80 },
    cols, rows, start: { col: 0, row: 0, heading_deg: 0 }, levels: [{ level: 0, elevation_mm: 0 }], tiles, victims: [],
  }
}
