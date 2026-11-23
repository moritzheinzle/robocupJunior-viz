import { mazeLines, mazeTiles, victimTypes } from '../../../ds/data-colors'
import type { ResolvedTheme } from '../../../ds/theme'
import { DELTA, DIRS, type Dir, type MapModel, type MapTile } from './model'
import { classifyEdges, edgeId, tofRays, type SensorGroup } from './slam'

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
  /** ToF readings in metres keyed like `arena.state.tof` (front_left, ...). */
  tof?: Record<string, number>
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
  /** Recent robot positions (world metres x, z and floor), oldest first. */
  trail?: [number, number, number][]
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
  // Tiles keep the rule colours in both themes, so everything drawn on them uses the dark ink with a light outline.
  const ink = mazeLines.light.wall
  const paper = mazeLines.dark.wall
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

  // SLAM overlay under the walls: unexplored tiles are dimmed, mapped tiles keep their full colours
  const edges = opt.showOverlay && overlay && level ? classifyEdges(level.tiles, overlay.walls, overlay.visited, opt.floor) : []
  const kindOf = new Map(edges.map((e) => [edgeId(e.col, e.row, e.dir), e.kind]))
  if (opt.showOverlay && overlay) {
    const seen = new Set(overlay.visited.filter((v) => v[2] === opt.floor).map((v) => `${v[0]},${v[1]}`))
    ctx.fillStyle = pal.bg
    ctx.globalAlpha = 0.5
    for (const t of level?.tiles ?? []) {
      if (t.void || seen.has(`${t.col},${t.row}`)) continue
      const [x, y] = tileToScreen(view, t.col, t.row)
      ctx.fillRect(x, y, s, s)
    }
    ctx.globalAlpha = 1
    // mapped walls: a soft halo under the solid wall
    ctx.strokeStyle = ink
    ctx.globalAlpha = 0.14
    ctx.lineCap = 'round'
    ctx.lineWidth = Math.max(5, s * 0.14)
    ctx.beginPath()
    for (const e of edges) {
      if (e.kind !== 'mapped') continue
      const [x0, y0, x1, y1] = wallSegment(view, e.col, e.row, e.dir)
      ctx.moveTo(x0, y0)
      ctx.lineTo(x1, y1)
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
  type Seg = [number, number, number, number]
  const solid: Seg[] = []
  const faint: Seg[] = []
  const missed: Seg[] = []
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
      const kind = opt.showOverlay && overlay ? (kindOf.get(edgeId(t.col, t.row, d)) ?? 'unknown') : 'mapped'
      const path = kind === 'missed' ? missed : kind === 'unknown' ? faint : solid
      path.push([x0, y0, x1, y1])
    }
  }
  const strokeWalls = (segs: Seg[], alpha: number, dash: number[]) => {
    if (!segs.length) return
    ctx.beginPath()
    for (const [x0, y0, x1, y1] of segs) {
      ctx.moveTo(x0, y0)
      ctx.lineTo(x1, y1)
    }
    ctx.globalAlpha = alpha
    ctx.setLineDash(dash)
    ctx.strokeStyle = mazeLines.dark.wall
    ctx.lineWidth = wallW + 2
    ctx.stroke()
    ctx.strokeStyle = mazeLines.light.wall
    ctx.lineWidth = wallW
    ctx.stroke()
    ctx.setLineDash([])
    ctx.globalAlpha = 1
  }
  strokeWalls(solid, 1, [])
  strokeWalls(faint, 0.4, [])
  if (edges.length) {
    strokeWalls(missed, 1, [Math.max(4, s * 0.14), Math.max(3, s * 0.08)])
    // false walls: found by the sensors but not real, dotted
    ctx.strokeStyle = ink
    ctx.lineWidth = Math.max(2, s * 0.05)
    ctx.setLineDash([1, Math.max(4, s * 0.08)])
    ctx.beginPath()
    for (const e of edges) {
      if (e.kind !== 'false') continue
      const [x0, y0, x1, y1] = wallSegment(view, e.col, e.row, e.dir)
      ctx.moveTo(x0, y0)
      ctx.lineTo(x1, y1)
    }
    ctx.stroke()
    ctx.setLineDash([])
  }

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
    ctx.strokeStyle = ink
    ctx.lineWidth = 1.5
    ctx.setLineDash([3, 3])
    ctx.strokeRect(x + s * 0.12, y + s * 0.12, s * 0.76, s * 0.76)
    ctx.setLineDash([])
  }

  const onFloor = pose?.floor === opt.floor
  // path trail: a smooth line whose tail fades out
  if (opt.showOverlay && opt.trail && opt.trail.length > 1) drawTrail(ctx, view, model.tileSizeM, opt.trail, opt.floor, ink)
  if (opt.showOverlay && pose?.tof && onFloor) drawTof(ctx, view, model.tileSizeM, pose, pal, ink)

  // robot: body disc, a bold heading wedge, two chevrons ahead and the faint view cones of the side cameras
  if (pose) {
    const [px, py] = worldToScreen(view, model.tileSizeM, pose.x, pose.z)
    const a = (pose.yawDeg * Math.PI) / 180
    const r = Math.max(7, s * 0.22)
    const base = onFloor ? 1 : 0.35
    ctx.save()
    ctx.translate(px, py)
    // local +y points forward (screen: x = sin(yaw), y = cos(yaw))
    ctx.rotate(-a)
    ctx.lineJoin = 'round'
    ctx.lineCap = 'round'
    ctx.fillStyle = ink
    for (const side of [-1, 1]) {
      ctx.globalAlpha = base * 0.07
      ctx.beginPath()
      ctx.moveTo(0, 0)
      ctx.arc(0, 0, r * 4.2, Math.PI / 2 + side * Math.PI / 2 - 1.2, Math.PI / 2 + side * Math.PI / 2 + 1.2)
      ctx.closePath()
      ctx.fill()
    }
    ctx.strokeStyle = ink
    ctx.lineWidth = Math.max(2, r * 0.22)
    for (const [d, al] of [[2.15, 0.85], [2.8, 0.45]] as const) {
      ctx.globalAlpha = base * al
      ctx.beginPath()
      ctx.moveTo(-r * 0.55, d * r - r * 0.55)
      ctx.lineTo(0, d * r)
      ctx.lineTo(r * 0.55, d * r - r * 0.55)
      ctx.stroke()
    }
    ctx.globalAlpha = base
    ctx.fillStyle = ink
    ctx.strokeStyle = paper
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.arc(0, 0, r, 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
    ctx.fillStyle = paper
    ctx.beginPath()
    ctx.moveTo(0, r * 0.72)
    ctx.lineTo(-r * 0.5, -r * 0.35)
    ctx.lineTo(r * 0.5, -r * 0.35)
    ctx.closePath()
    ctx.fill()
    ctx.restore()
    ctx.globalAlpha = 1
  }
}

/** Fading path trail: older segments are fainter and thinner. */
function drawTrail(ctx: CanvasRenderingContext2D, v: View, tileM: number, trail: [number, number, number][], floor: number, color: string): void {
  const pts = trail.filter((p) => p[2] === floor).map((p) => worldToScreen(v, tileM, p[0], p[1]))
  if (pts.length < 2) return
  ctx.strokeStyle = color
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  const n = pts.length
  const step = Math.max(1, Math.floor(n / 80)) // at most ~80 strokes, each a run of segments
  for (let i = 0; i < n - 1; i += step) {
    const t = (i + step) / n
    ctx.globalAlpha = 0.08 + 0.65 * t * t
    ctx.lineWidth = 1.5 + 2.5 * t
    ctx.beginPath()
    ctx.moveTo(pts[i][0], pts[i][1])
    const end = Math.min(n - 1, i + step)
    for (let k = i + 1; k <= end; k++) ctx.lineTo(pts[k][0], pts[k][1])
    ctx.stroke()
  }
  ctx.globalAlpha = 1
}

/** Dash patterns tell the sensor groups apart without colour; readings under the safety threshold use the danger colour. */
const GROUP_DASH: Record<SensorGroup, number[]> = { front: [], left: [7, 3], right: [2, 3], back: [1, 4] }

function drawTof(ctx: CanvasRenderingContext2D, v: View, tileM: number, pose: Pose, pal: MapPalette, ink: string): void {
  ctx.lineCap = 'round'
  for (const ray of tofRays(pose.x, pose.z, pose.yawDeg, pose.tof ?? {})) {
    const [x0, y0] = worldToScreen(v, tileM, ray.x0, ray.z0)
    const [x1, y1] = worldToScreen(v, tileM, ray.x1, ray.z1)
    const col = ray.warn ? pal.danger : ink
    ctx.strokeStyle = col
    ctx.lineWidth = ray.warn ? 2.5 : 1.75
    ctx.setLineDash(GROUP_DASH[ray.group])
    // fade along the length: four pieces with falling alpha
    const FADE = [0.85, 0.6, 0.4, 0.22]
    for (let i = 0; i < FADE.length; i++) {
      const t0 = i / FADE.length
      const t1 = (i + 1) / FADE.length
      ctx.globalAlpha = FADE[i]
      ctx.beginPath()
      ctx.moveTo(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0)
      ctx.lineTo(x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)
      ctx.stroke()
    }
    ctx.setLineDash([])
    // hit marker: filled dot with a soft ring; no-hit beams end in a small open dot
    if (ray.hit) {
      ctx.fillStyle = col
      ctx.globalAlpha = 0.2
      ctx.beginPath()
      ctx.arc(x1, y1, ray.warn ? 7 : 5.5, 0, Math.PI * 2)
      ctx.fill()
      ctx.globalAlpha = 1
      ctx.beginPath()
      ctx.arc(x1, y1, ray.warn ? 3.2 : 2.4, 0, Math.PI * 2)
      ctx.fill()
    } else {
      ctx.globalAlpha = 0.4
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.arc(x1, y1, 2, 0, Math.PI * 2)
      ctx.stroke()
    }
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
