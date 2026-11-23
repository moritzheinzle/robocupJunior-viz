import { mazeLines, mazeTiles, victimTypes } from '../../../ds/data-colors'
import type { ResolvedTheme } from '../../../ds/theme'
import { DELTA, DIRS, WALL_BIT, type Dir, type MapModel, type MapTile } from './model'

/** Live data of the `arena.map` topic (subset used for drawing). */
export interface MapOverlay {
  visited: number[][]
  walls: number[][]
  victims: { col: number; row: number; floor: number; side: string; label: string }[]
}

export interface Pose {
  x: number
  z: number
  yawDeg: number
  floor: number
}

/** CSS colours of the host UI (read from tokens by the component) so the canvas follows the theme. */
export interface MapPalette {
  bg: string
  text: string
  muted: string
  danger: string
}

/** Reads the palette from the theme tokens of `el` (the canvas redraws when the theme changes). */
export function readMapPalette(el: HTMLElement): MapPalette {
  const cs = getComputedStyle(el)
  const v = (n: string) => cs.getPropertyValue(n).trim()
  return { bg: v('--surface'), text: v('--text'), muted: v('--text-muted'), danger: v('--danger') }
}

export interface View {
  /** Pixels (CSS) per tile. */
  scale: number
  /** Screen position of the world-grid origin (tile 0,0 top-left corner). */
  ox: number
  oy: number
}

export interface DrawOptions {
  theme: ResolvedTheme
  palette: MapPalette
  floor: number
  showOverlay: boolean
}

export const MIN_SCALE = 8
export const MAX_SCALE = 400

/** Fit the whole maze into a w x h box with a margin. */
export function fitView(model: Pick<MapModel, 'cols' | 'rows'>, w: number, h: number, margin = 24): View {
  const cols = Math.max(1, model.cols)
  const rows = Math.max(1, model.rows)
  const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, Math.min((w - 2 * margin) / cols, (h - 2 * margin) / rows)))
  return { scale, ox: (w - cols * scale) / 2, oy: (h - rows * scale) / 2 }
}

/** Zoom keeping the world point under (px, py) fixed. */
export function zoomAt(view: View, px: number, py: number, factor: number): View {
  const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, view.scale * factor))
  const k = scale / view.scale
  return { scale, ox: px - (px - view.ox) * k, oy: py - (py - view.oy) * k }
}

export const tileToScreen = (v: View, col: number, row: number): [number, number] => [v.ox + col * v.scale, v.oy + row * v.scale]
export const screenToTile = (v: View, x: number, y: number): [number, number] => [(x - v.ox) / v.scale, (y - v.oy) / v.scale]
/** World metres (x east, z south) to screen. */
export const worldToScreen = (v: View, tileSizeM: number, x: number, z: number): [number, number] => [v.ox + (x / tileSizeM) * v.scale, v.oy + (z / tileSizeM) * v.scale]

const key = (c: number, r: number, f: number) => `${c},${r},${f}`

function wallSegment(v: View, col: number, row: number, d: Dir): [number, number, number, number] {
  const [x, y] = tileToScreen(v, col, row)
  const s = v.scale
  if (d === 'N') return [x, y, x + s, y]
  if (d === 'S') return [x, y + s, x + s, y + s]
  if (d === 'W') return [x, y, x, y + s]
  return [x + s, y, x + s, y + s]
}

function victimColor(category: string, label: string, theme: ResolvedTheme): string {
  const t = victimTypes[theme]
  const k = (label || category).toLowerCase()
  if (k in t) return t[k as keyof typeof t]
  return category === 'cognitive' ? t.cognitive : t.happy
}

/**
 * Draws the maze, the SLAM overlay and the robot. Pure with respect to the context: every call is a plain 2D-canvas
 * call, so tests can pass a recording stub.
 */
export function drawMap(
  ctx: CanvasRenderingContext2D,
  model: MapModel,
  view: View,
  size: { w: number; h: number },
  overlay: MapOverlay | null,
  pose: Pose | null,
  opt: DrawOptions,
): void {
  const { palette: pal, theme } = opt
  const lines = mazeLines[theme]
  const lines0 = mazeLines.light
  const s = view.scale
  ctx.clearRect(0, 0, size.w, size.h)
  ctx.fillStyle = pal.bg
  ctx.fillRect(0, 0, size.w, size.h)

  const drawFloor = (level: number, alpha: number) => {
    const fl = model.floors.find((f) => f.level === level)
    if (!fl) return
    ctx.globalAlpha = alpha
    for (const t of fl.tiles) {
      if (t.void) continue
      const [x, y] = tileToScreen(view, t.col, t.row)
      ctx.fillStyle = mazeTiles[t.surface]
      ctx.fillRect(x, y, s, s)
      if (t.hazard) drawHatch(ctx, x, y, s, lines.grid)
      if (t.bump) {
        ctx.fillStyle = lines.grid
        ctx.fillRect(x + s * 0.1, y + s * 0.45, s * 0.8, s * 0.1)
      }
    }
    // grid
    ctx.strokeStyle = lines.grid
    ctx.lineWidth = 1
    ctx.beginPath()
    for (const t of fl.tiles) {
      if (t.void) continue
      const [x, y] = tileToScreen(view, t.col, t.row)
      ctx.rect(x + 0.5, y + 0.5, s, s)
    }
    ctx.stroke()
    ctx.globalAlpha = 1
  }

  if (opt.floor !== 0) drawFloor(0, 0.3)
  drawFloor(opt.floor, 1)

  // ramps (an arrow-chevron pattern pointing uphill is unknown, so a direction arrow + stripes)
  for (const r of model.ramps) {
    const [x, y] = tileToScreen(view, r.col, r.row)
    ctx.fillStyle = lines.grid
    ctx.globalAlpha = 0.6
    ctx.fillRect(x, y, s, s)
    ctx.globalAlpha = 1
    ctx.strokeStyle = lines.wall
    ctx.lineWidth = 1
    ctx.beginPath()
    const horiz = r.dir === 'E' || r.dir === 'W'
    for (let k = 1; k < 5; k++) {
      const f = k / 5
      if (horiz) {
        ctx.moveTo(x + f * s, y + s * 0.15)
        ctx.lineTo(x + f * s, y + s * 0.85)
      } else {
        ctx.moveTo(x + s * 0.15, y + f * s)
        ctx.lineTo(x + s * 0.85, y + f * s)
      }
    }
    ctx.stroke()
  }

  const level = model.floors.find((f) => f.level === opt.floor)

  // SLAM overlay under the walls: visited tiles get a neutral dark veil (tiles keep rule colours in both themes)
  if (opt.showOverlay && overlay) {
    ctx.fillStyle = lines0.wall
    ctx.globalAlpha = 0.1
    for (const [c, r, f] of overlay.visited) {
      if (f !== opt.floor) continue
      const [x, y] = tileToScreen(view, c, r)
      ctx.fillRect(x, y, s, s)
    }
    ctx.globalAlpha = 1
    // ToF-mapped walls: a neutral grey halo that the solid walls are drawn over
    ctx.strokeStyle = pal.muted
    ctx.globalAlpha = 0.6
    ctx.lineCap = 'round'
    ctx.lineWidth = Math.max(5, s * 0.14)
    ctx.beginPath()
    for (const [c, r, f, mask] of overlay.walls) {
      if (f !== opt.floor) continue
      for (const d of DIRS) {
        if (!(mask & WALL_BIT[d])) continue
        const [x0, y0, x1, y1] = wallSegment(view, c, r, d)
        ctx.moveTo(x0, y0)
        ctx.lineTo(x1, y1)
      }
    }
    ctx.stroke()
    ctx.globalAlpha = 1
  }

  // obstacles
  for (const t of level?.tiles ?? []) {
    for (const o of t.obstacles) {
      const [x, y] = tileToScreen(view, t.col, t.row)
      ctx.fillStyle = pal.muted
      if (o.shape === 'cylinder') {
        ctx.beginPath()
        ctx.arc(x + o.x * s, y + o.y * s, (o.r / model.tileSizeM) * s, 0, Math.PI * 2)
        ctx.fill()
      } else {
        const r = (o.r / model.tileSizeM) * s
        ctx.fillRect(x + o.x * s - r, y + o.y * s - r, 2 * r, 2 * r)
      }
    }
  }

  // walls (shared edges are drawn once by the tile that owns N/W, and by the neighbour-less E/S)
  // Tiles keep the rule colours in both themes, so walls are always dark with a light outline (visible on tiles and background).
  ctx.lineCap = 'round'
  const wallW = Math.max(1.5, s * 0.06)
  ctx.beginPath()
  const byPos = new Map<string, MapTile>()
  for (const t of level?.tiles ?? []) byPos.set(key(t.col, t.row, 0), t)
  for (const t of level?.tiles ?? []) {
    for (const d of DIRS) {
      if (!t.walls[d]) continue
      if (d === 'S' || d === 'E') {
        const [dx, dy] = DELTA[d]
        const n = byPos.get(key(t.col + dx, t.row + dy, 0))
        if (n?.walls[d === 'S' ? 'N' : 'W']) continue // neighbour draws it
      }
      const [x0, y0, x1, y1] = wallSegment(view, t.col, t.row, d)
      ctx.moveTo(x0, y0)
      ctx.lineTo(x1, y1)
    }
  }
  ctx.strokeStyle = mazeLines.dark.wall
  ctx.lineWidth = wallW + 2
  ctx.stroke()
  ctx.strokeStyle = mazeLines.light.wall
  ctx.lineWidth = wallW
  ctx.stroke()

  // victims from the maze (small ticks on the wall)
  for (const t of level?.tiles ?? []) {
    for (const v of t.victims) {
      const [x0, y0, x1, y1] = wallSegment(view, t.col, t.row, v.side)
      const mx = (x0 + x1) / 2
      const my = (y0 + y1) / 2
      const [dx, dy] = DELTA[v.side]
      const rr = Math.max(2, s * 0.07)
      ctx.fillStyle = victimColor(v.category, '', theme)
      ctx.globalAlpha = 0.55
      ctx.beginPath()
      ctx.arc(mx - dx * rr * 1.4, my - dy * rr * 1.4, rr, 0, Math.PI * 2)
      ctx.fill()
      ctx.globalAlpha = 1
    }
  }

  // SLAM: mapped victims
  if (opt.showOverlay && overlay) {
    for (const v of overlay.victims) {
      if (v.floor !== opt.floor) continue
      const d = (v.side || 'N').charAt(0).toUpperCase() as Dir
      const [x0, y0, x1, y1] = wallSegment(view, v.col, v.row, DELTA[d] ? d : 'N')
      const rr = Math.max(3, s * 0.1)
      ctx.fillStyle = victimColor('smiley', v.label, theme)
      ctx.strokeStyle = pal.bg
      ctx.lineWidth = 1.5
      ctx.beginPath()
      ctx.arc((x0 + x1) / 2, (y0 + y1) / 2, rr, 0, Math.PI * 2)
      ctx.fill()
      ctx.stroke()
    }
  }

  // start marker
  if (model.start.floor === opt.floor) {
    const [x, y] = tileToScreen(view, model.start.col, model.start.row)
    ctx.strokeStyle = pal.text
    ctx.lineWidth = 1.5
    ctx.setLineDash([3, 3])
    ctx.strokeRect(x + s * 0.12, y + s * 0.12, s * 0.76, s * 0.76)
    ctx.setLineDash([])
  }

  // robot
  if (pose) {
    const [px, py] = worldToScreen(view, model.tileSizeM, pose.x, pose.z)
    const a = (pose.yawDeg * Math.PI) / 180
    const fx = Math.sin(a)
    const fy = Math.cos(a)
    const r = Math.max(6, s * 0.2)
    ctx.globalAlpha = pose.floor === opt.floor ? 1 : 0.35
    ctx.fillStyle = pal.text
    ctx.strokeStyle = pal.bg
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(px + fx * r * 1.3, py + fy * r * 1.3)
    ctx.lineTo(px - fx * r * 0.9 - fy * r * 0.85, py - fy * r * 0.9 + fx * r * 0.85)
    ctx.lineTo(px - fx * r * 0.9 + fy * r * 0.85, py - fy * r * 0.9 - fx * r * 0.85)
    ctx.closePath()
    ctx.fill()
    ctx.stroke()
    ctx.globalAlpha = 1
  }
}

function drawHatch(ctx: CanvasRenderingContext2D, x: number, y: number, s: number, color: string): void {
  ctx.save()
  ctx.beginPath()
  ctx.rect(x, y, s, s)
  ctx.clip()
  ctx.strokeStyle = color
  ctx.lineWidth = 1
  ctx.beginPath()
  const step = Math.max(5, s / 6)
  for (let k = -s; k < s; k += step) {
    ctx.moveTo(x + k, y + s)
    ctx.lineTo(x + k + s, y)
  }
  ctx.stroke()
  ctx.restore()
}
