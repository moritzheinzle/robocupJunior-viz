import type { components } from '../../api/schema'

type G = components['schemas']

export type Side = 'N' | 'E' | 'S' | 'W'
export const SIDES: Side[] = ['N', 'E', 'S', 'W']
export type Surface = G['TileDoc']['surface']
export const OPPOSITE: Record<Side, Side> = { N: 'S', S: 'N', E: 'W', W: 'E' }
export const SIDE_DELTA: Record<Side, [number, number]> = { N: [0, -1], E: [1, 0], S: [0, 1], W: [-1, 0] }

// The generated types mark every field with a server default optional. The server always sends them, so the editor
// works on these complete shapes; they stay assignable to the generated request types.
export interface ObstacleDoc {
  shape: 'cylinder' | 'box'
  x: number
  y: number
  radius_mm: number
  width_mm: number
  depth_mm: number
  height_mm: number
}
export interface SpeedBumpDoc {
  height_mm: number
  orientation: 'N-S' | 'E-W'
}
export interface WallsDoc {
  N: boolean
  E: boolean
  S: boolean
  W: boolean
}
export interface TileDoc {
  level: number
  col: number
  row: number
  surface: Surface
  walls: WallsDoc
  hazard_zone: boolean
  debris: boolean
  elevation_mm: number | null
  speed_bump: SpeedBumpDoc | null
  obstacles: ObstacleDoc[]
  ramp: { direction: Side; end_elevation_mm: number } | null
  layer: number | null
}
export interface VictimDoc {
  id: string
  level: number
  col: number
  row: number
  side: Side
  category: 'smiley' | 'cognitive'
  subtype: string
  wall_pos: { x: number; y: number | null }
  offset_y_mm: number
  rotation_deg: number
  scale: number
  diameter_mm: number
  protrusion_mm: number
  style: { stroke_color: string; stroke_width: number; bg_color: string; eye_shape: 'circle' | 'oval' | 'arc' | 'dot' }
  rings: string[]
}
export interface MazeDoc {
  format: 'rcj-maze-doc/1'
  name: string
  settings: {
    tile_size_mm: number
    wall_height_mm: number
    wall_thickness_mm: number
    ceiling_clearance_mm: number
    ramp_elevation_mm: number
  }
  cols: number
  rows: number
  start: { col: number; row: number; heading_deg: number }
  levels: { level: number; elevation_mm: number }[]
  tiles: TileDoc[]
  victims: VictimDoc[]
}

export type IssueDto = G['IssueDto']
export type MazeInfo = G['MazeInfo']
export type GeneratorParams = G['GeneratorParams']

/** A wall edge on the grid: `h` is the top edge of tile (col,row), `v` its left edge. Shared edges have one identity. */
export interface Edge {
  o: 'h' | 'v'
  col: number
  row: number
}

export interface Cell {
  col: number
  row: number
}

export const cellKey = (c: number, r: number): string => `${c},${r}`
