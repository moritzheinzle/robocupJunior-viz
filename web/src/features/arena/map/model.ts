/** Normalises an RCJMaze 2027.1 document (GET /api/arena/maze) into world-grid tiles for the 2D view. */

export type Dir = 'N' | 'E' | 'S' | 'W'
export const DIRS: Dir[] = ['N', 'E', 'S', 'W']
/** Wall bit masks of `arena.map.walls`. */
export const WALL_BIT: Record<Dir, number> = { N: 1, E: 2, S: 4, W: 8 }
export const DELTA: Record<Dir, [number, number]> = { N: [0, -1], E: [1, 0], S: [0, 1], W: [-1, 0] }

export type Surface = 'standard' | 'silver' | 'black' | 'blue' | 'red'

interface RawWall {
  type?: string
  victims?: { category?: string; state?: string; smiley?: { expression?: string } }[]
}
interface RawCell {
  x: number
  y: number
  type?: string
  surface?: Surface
  hazard_zone?: boolean
  speed_bump?: unknown
  obstacles?: { shape: string; pos: { x: number; y: number }; radius_mm?: number; width_mm?: number; depth_mm?: number }[]
  walls?: Partial<Record<Dir, RawWall>>
}
interface RawConn {
  type?: string
  from: { floor: number; x: number; y: number; exit_dir?: Dir }
  length_tiles?: number
}
export interface MazeDoc {
  metadata?: { name?: string; tile_size_mm?: number }
  environment: {
    start_tile?: { floor: number; x: number; y: number; orientation?: Dir }
    floors: {
      level: number
      name?: string
      elevation_mm?: number
      grid_offset?: { x: number; y: number }
      dimensions: { width: number; height: number }
      cells: RawCell[]
    }[]
    connections?: RawConn[]
  }
}

export interface MapVictim {
  side: Dir
  category: string
  state?: string
}
export interface MapTile {
  col: number
  row: number
  surface: Surface
  hazard: boolean
  bump: boolean
  void: boolean
  walls: Record<Dir, boolean>
  victims: MapVictim[]
  obstacles: { shape: string; x: number; y: number; r: number }[]
}
export interface MapRamp {
  col: number
  row: number
  dir: Dir
  stairs: boolean
  /** Both floors the ramp connects. */
  floors: number[]
}
export interface MapFloor {
  level: number
  name: string
  elevationM: number
  tiles: MapTile[]
}
export interface MapModel {
  name: string
  cols: number
  rows: number
  tileSizeM: number
  floors: MapFloor[]
  ramps: MapRamp[]
  start: { col: number; row: number; floor: number }
}

export function buildMapModel(doc: MazeDoc): MapModel {
  const env = doc.environment
  const tileSizeM = (doc.metadata?.tile_size_mm ?? 300) / 1000
  let cols = 0
  let rows = 0
  const floors: MapFloor[] = env.floors
    .slice()
    .sort((a, b) => a.level - b.level)
    .map((f) => {
      const ox = f.grid_offset?.x ?? 0
      const oy = f.grid_offset?.y ?? 0
      cols = Math.max(cols, ox + f.dimensions.width)
      rows = Math.max(rows, oy + f.dimensions.height)
      const tiles: MapTile[] = f.cells.map((c) => {
        const walls = { N: false, E: false, S: false, W: false }
        const victims: MapVictim[] = []
        for (const d of DIRS) {
          const w = c.walls?.[d]
          if (w?.type === 'solid') walls[d] = true
          for (const v of w?.victims ?? []) victims.push({ side: d, category: v.category ?? 'smiley', state: v.state })
        }
        return {
          col: ox + c.x,
          row: oy + c.y,
          surface: c.surface ?? 'standard',
          hazard: !!c.hazard_zone,
          bump: !!c.speed_bump,
          void: c.type === 'void',
          walls,
          victims,
          obstacles: (c.obstacles ?? []).map((o) => ({
            shape: o.shape,
            x: o.pos.x,
            y: o.pos.y,
            r: o.shape === 'cylinder' ? (o.radius_mm ?? 40) / 1000 : Math.max(o.width_mm ?? 60, o.depth_mm ?? 60) / 2000,
          })),
        }
      })
      return { level: f.level, name: f.name ?? `Floor ${f.level}`, elevationM: (f.elevation_mm ?? 0) / 1000, tiles }
    })
  const offset = new Map(env.floors.map((f) => [f.level, f.grid_offset ?? { x: 0, y: 0 }]))
  const ramps: MapRamp[] = []
  for (const c of env.connections ?? []) {
    const dir = c.from.exit_dir ?? 'E'
    const o = offset.get(c.from.floor) ?? { x: 0, y: 0 }
    const [dx, dy] = DELTA[dir]
    for (let k = 1; k <= (c.length_tiles ?? 1); k++) {
      ramps.push({ col: o.x + c.from.x + dx * k, row: o.y + c.from.y + dy * k, dir, stairs: c.type === 'stairs', floors: [c.from.floor] })
    }
  }
  const st = env.start_tile ?? { floor: 0, x: 0, y: 0 }
  const so = offset.get(st.floor) ?? { x: 0, y: 0 }
  return {
    name: doc.metadata?.name ?? 'Maze',
    cols,
    rows,
    tileSizeM,
    floors,
    ramps,
    start: { col: so.x + st.x, row: so.y + st.y, floor: st.floor },
  }
}

/** Index of the floor whose elevation is closest to the robot height. */
export function floorAtHeight(model: MapModel, y: number): number {
  let best = model.floors[0]?.level ?? 0
  let bd = Infinity
  for (const f of model.floors) {
    const d = Math.abs(f.elevationM - y)
    if (d < bd) {
      bd = d
      best = f.level
    }
  }
  return best
}
