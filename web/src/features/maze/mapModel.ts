/** Adapts the flat editable MazeDoc to the Arena 2D map model so the editor reuses `drawMap` for the base layer. */
import type { MapFloor, MapModel, MapRamp, MapTile } from '../arena/map/model'
import { levelList } from './edit'
import type { MazeDoc, Surface, TileDoc } from './types'

const baseSurface = (s: Surface): MapTile['surface'] => (s === 'ramp' ? 'standard' : s)

function toMapTile(t: TileDoc): MapTile {
  return {
    col: t.col,
    row: t.row,
    surface: baseSurface(t.surface),
    hazard: t.hazard_zone,
    bump: !!t.speed_bump,
    void: false,
    walls: { ...t.walls },
    victims: [], // the editor draws its own, selectable victim markers
    obstacles: t.obstacles.map((o) => ({
      shape: o.shape,
      x: o.x,
      y: o.y,
      r: o.shape === 'cylinder' ? o.radius_mm / 1000 : Math.max(o.width_mm, o.depth_mm) / 2000,
    })),
  }
}

/**
 * One `MapModel` for the editor view of `level`: all floors (the base layer ghosts level 0 under upper floors), and
 * only the ramps that touch the active level (on their own level and where they arrive).
 */
export function docToMapModel(doc: MazeDoc, level: number): MapModel {
  const tileSizeM = doc.settings.tile_size_mm / 1000
  const levels = levelList(doc)
  const floors: MapFloor[] = levels.map((lv) => ({
    level: lv,
    name: lv === 0 ? 'Ground' : `Floor ${lv}`,
    elevationM: (doc.levels.find((l) => l.level === lv)?.elevation_mm ?? 0) / 1000,
    tiles: doc.tiles.filter((t) => t.level === lv).map((t) => toMapTile(t)),
  }))
  const ramps: MapRamp[] = doc.tiles
    .filter((t) => t.surface === 'ramp' && t.ramp && (t.level === level || t.level + 1 === level))
    .map((t) => ({ col: t.col, row: t.row, dir: t.ramp!.direction, stairs: false, floors: [t.level] }))
  return {
    name: doc.name,
    cols: doc.cols,
    rows: doc.rows,
    tileSizeM,
    floors,
    ramps,
    start: { col: doc.start.col, row: doc.start.row, floor: 0 },
  }
}
