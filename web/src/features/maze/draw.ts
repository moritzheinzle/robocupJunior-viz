/** Editor canvas: the Arena base map (`drawMap`) plus editing overlays. Plain 2D-canvas calls only. */
import { cognitiveRings, victimTypes } from '../../ds/data-colors'
import type { ResolvedTheme } from '../../ds/theme'
import { drawMap, tileToScreen, type MapPalette, type View } from '../arena/map/draw'
import type { MapModel } from '../arena/map/model'
import { tileAt } from './edit'
import type { Hit } from './hit'
import { victimPoint } from './hit'
import type { Pulse, Tool } from './store'
import type { Cell, Edge, MazeDoc, Side, VictimDoc } from './types'
import { ringsFromHex, victimColorKey } from './victims'

export const PULSE_MS = 1400

export interface EditorDrawState {
  theme: ResolvedTheme
  palette: MapPalette
  level: number
  tool: Tool
  hover: Hit | null
  selection: Cell[]
  selectedVictim: string | null
  marquee: { a: Cell; b: Cell } | null
  markers: Map<string, 'error' | 'warning'>
  /** Issue edges, drawn in the issue colour. */
  issueEdges: { edge: Edge; severity: 'error' | 'warning' }[]
  pulse: Pulse | null
  now: number
  /** Ghost of the victim that a click would place. */
  ghost: { side: Side; x: number; col: number; row: number; kind: VictimDoc } | null
  dragVictim: string | null
}

const sideLine = (v: View, col: number, row: number, side: Side): [number, number, number, number] => {
  const [x, y] = tileToScreen(v, col, row)
  const s = v.scale
  if (side === 'N') return [x, y, x + s, y]
  if (side === 'S') return [x, y + s, x + s, y + s]
  if (side === 'W') return [x, y, x, y + s]
  return [x + s, y, x + s, y + s]
}

function edgeLine(v: View, e: Edge): [number, number, number, number] {
  const [x, y] = tileToScreen(v, e.col, e.row)
  return e.o === 'h' ? [x, y, x + v.scale, y] : [x, y, x, y + v.scale]
}

function alpha(ctx: CanvasRenderingContext2D, a: number, fn: () => void) {
  const prev = ctx.globalAlpha
  ctx.globalAlpha = a
  fn()
  ctx.globalAlpha = prev
}

export function drawVictimMarker(
  ctx: CanvasRenderingContext2D,
  v: Pick<VictimDoc, 'category' | 'subtype' | 'rings'>,
  x: number,
  y: number,
  r: number,
  theme: ResolvedTheme,
  pal: MapPalette,
  selected = false,
): void {
  const color = victimTypes[theme][victimColorKey(v)]
  ctx.beginPath()
  ctx.arc(x, y, r + 1.5, 0, Math.PI * 2)
  ctx.fillStyle = pal.bg
  ctx.fill()
  if (v.category === 'cognitive' && v.rings.length) {
    const vals = ringsFromHex(v.rings)
    const n = vals.length
    for (let i = 0; i < n; i++) {
      ctx.beginPath()
      ctx.arc(x, y, r * (1 - i / n), 0, Math.PI * 2)
      ctx.fillStyle = cognitiveRings[String(vals[i]) as keyof typeof cognitiveRings] ?? color
      ctx.fill()
    }
    ctx.lineWidth = 1.5
    ctx.strokeStyle = color
    ctx.beginPath()
    ctx.arc(x, y, r, 0, Math.PI * 2)
    ctx.stroke()
  } else {
    ctx.beginPath()
    ctx.arc(x, y, r, 0, Math.PI * 2)
    ctx.fillStyle = color
    ctx.fill()
    if (r >= 6) {
      // smiley mouth: happy smile, sad frown, neutral line
      ctx.strokeStyle = pal.bg
      ctx.lineWidth = Math.max(1, r * 0.16)
      ctx.lineCap = 'round'
      ctx.beginPath()
      const m = v.subtype === 'sad' ? -1 : v.subtype === 'neutral' ? 0 : 1
      if (m === 0) {
        ctx.moveTo(x - r * 0.45, y + r * 0.25)
        ctx.lineTo(x + r * 0.45, y + r * 0.25)
      } else {
        ctx.arc(x, y + (m === 1 ? 0 : r * 0.6), r * 0.45, m === 1 ? 0.15 * Math.PI : 1.15 * Math.PI, m === 1 ? 0.85 * Math.PI : 1.85 * Math.PI)
      }
      ctx.stroke()
      ctx.fillStyle = pal.bg
      for (const dx of [-0.32, 0.32]) {
        ctx.beginPath()
        ctx.arc(x + dx * r, y - r * 0.28, Math.max(0.8, r * 0.1), 0, Math.PI * 2)
        ctx.fill()
      }
    }
  }
  if (selected) {
    ctx.strokeStyle = pal.text
    ctx.lineWidth = 2
    ctx.beginPath()
    ctx.arc(x, y, r + 4, 0, Math.PI * 2)
    ctx.stroke()
  }
}

function drawBadge(ctx: CanvasRenderingContext2D, x: number, y: number, kind: 'error' | 'warning', pal: MapPalette) {
  const r = 6.5
  ctx.beginPath()
  ctx.arc(x, y, r, 0, Math.PI * 2)
  ctx.fillStyle = kind === 'error' ? pal.danger : pal.bg
  ctx.fill()
  ctx.lineWidth = 1.5
  ctx.strokeStyle = kind === 'error' ? pal.bg : pal.text
  ctx.stroke()
  ctx.fillStyle = kind === 'error' ? pal.bg : pal.text
  ctx.fillRect(x - 0.8, y - 3.4, 1.6, 4.2)
  ctx.fillRect(x - 0.8, y + 1.7, 1.6, 1.6)
}

function arrow(ctx: CanvasRenderingContext2D, cx: number, cy: number, dx: number, dy: number, size: number) {
  ctx.beginPath()
  ctx.moveTo(cx + dx * size, cy + dy * size)
  ctx.lineTo(cx - dx * size * 0.7 - dy * size * 0.8, cy - dy * size * 0.7 + dx * size * 0.8)
  ctx.lineTo(cx - dx * size * 0.7 + dy * size * 0.8, cy - dy * size * 0.7 - dx * size * 0.8)
  ctx.closePath()
}

const DIR_VEC: Record<Side, [number, number]> = { N: [0, -1], E: [1, 0], S: [0, 1], W: [-1, 0] }

/** Draws the whole editor view. Returns true while an animation (the issue pulse) still needs frames. */
export function drawEditor(
  ctx: CanvasRenderingContext2D,
  doc: MazeDoc,
  model: MapModel,
  view: View,
  size: { w: number; h: number },
  st: EditorDrawState,
): boolean {
  const { palette: pal, theme } = st
  const s = view.scale
  drawMap(ctx, model, view, size, null, null, { theme, palette: pal, floor: st.level, showOverlay: false })

  // grid frame + markers on cells that have no tile on this level (so upper floors can be painted)
  const [gx, gy] = tileToScreen(view, 0, 0)
  ctx.save()
  ctx.strokeStyle = pal.muted
  ctx.globalAlpha = 0.5
  ctx.lineWidth = 1
  ctx.setLineDash([4, 4])
  ctx.strokeRect(gx + 0.5, gy + 0.5, doc.cols * s, doc.rows * s)
  ctx.setLineDash([])
  ctx.globalAlpha = 0.45
  ctx.fillStyle = pal.muted
  for (let r = 0; r < doc.rows; r++) {
    for (let c = 0; c < doc.cols; c++) {
      if (tileAt(doc, st.level, c, r)) continue
      const [x, y] = tileToScreen(view, c, r)
      if (x > size.w || y > size.h || x + s < 0 || y + s < 0) continue
      ctx.beginPath()
      ctx.arc(x + s / 2, y + s / 2, Math.max(1.2, s * 0.03), 0, Math.PI * 2)
      ctx.fill()
    }
  }
  ctx.restore()

  // ramp direction arrows and debris dots
  for (const t of doc.tiles) {
    if (t.level !== st.level && !(t.surface === 'ramp' && t.level + 1 === st.level)) continue
    const [x, y] = tileToScreen(view, t.col, t.row)
    if (x > size.w || y > size.h || x + s < 0 || y + s < 0) continue
    if (t.surface === 'ramp' && t.ramp) {
      const [dx, dy] = DIR_VEC[t.ramp.direction]
      ctx.fillStyle = pal.text
      alpha(ctx, 0.85, () => {
        arrow(ctx, x + s / 2, y + s / 2, dx, dy, s * 0.2)
        ctx.fill()
      })
    }
    if (t.debris && t.level === st.level) {
      ctx.fillStyle = pal.text
      alpha(ctx, 0.55, () => {
        for (const [fx, fy] of [[0.25, 0.3], [0.6, 0.22], [0.42, 0.62], [0.75, 0.7], [0.2, 0.78]]) {
          ctx.beginPath()
          ctx.arc(x + fx * s, y + fy * s, Math.max(1, s * 0.025), 0, Math.PI * 2)
          ctx.fill()
        }
      })
    }
  }

  // start marker with heading (0 = south, 90 = east: forward is (sin, cos) on the ground plane)
  {
    const [x, y] = tileToScreen(view, doc.start.col, doc.start.row)
    const a = (doc.start.heading_deg * Math.PI) / 180
    ctx.fillStyle = pal.text
    ctx.strokeStyle = pal.bg
    ctx.lineWidth = 1.5
    arrow(ctx, x + s / 2, y + s / 2, Math.sin(a), Math.cos(a), Math.max(5, s * 0.17))
    ctx.stroke()
    ctx.fill()
  }

  // selected tiles
  if (st.selection.length) {
    ctx.fillStyle = pal.text
    alpha(ctx, 0.14, () => {
      for (const c of st.selection) {
        const [x, y] = tileToScreen(view, c.col, c.row)
        ctx.fillRect(x, y, s, s)
      }
    })
    ctx.strokeStyle = pal.text
    ctx.lineWidth = 2
    ctx.beginPath()
    for (const c of st.selection) {
      const [x, y] = tileToScreen(view, c.col, c.row)
      ctx.rect(x + 1, y + 1, s - 2, s - 2)
    }
    ctx.stroke()
  }

  // hover: tile outline, plus the edge under the pointer for the wall tool / the side for victims
  const h = st.hover
  if (h?.inside && !st.marquee) {
    const [x, y] = tileToScreen(view, h.col, h.row)
    ctx.strokeStyle = pal.text
    alpha(ctx, 0.55, () => {
      ctx.lineWidth = 1.5
      ctx.strokeRect(x + 0.75, y + 0.75, s - 1.5, s - 1.5)
    })
  }
  if (h && (st.tool === 'wall' || st.tool === 'select') && h.edge) {
    const [x0, y0, x1, y1] = edgeLine(view, h.edge)
    ctx.strokeStyle = pal.text
    ctx.lineCap = 'round'
    ctx.lineWidth = Math.max(4, s * 0.1)
    alpha(ctx, 0.4, () => {
      ctx.beginPath()
      ctx.moveTo(x0, y0)
      ctx.lineTo(x1, y1)
      ctx.stroke()
    })
  }
  if (h?.inside && st.tool === 'victim') {
    const [x0, y0, x1, y1] = sideLine(view, h.col, h.row, h.side)
    ctx.strokeStyle = pal.text
    ctx.lineCap = 'round'
    ctx.lineWidth = Math.max(3, s * 0.07)
    alpha(ctx, 0.4, () => {
      ctx.beginPath()
      ctx.moveTo(x0, y0)
      ctx.lineTo(x1, y1)
      ctx.stroke()
    })
  }

  // marquee
  if (st.marquee) {
    const c0 = Math.min(st.marquee.a.col, st.marquee.b.col)
    const c1 = Math.max(st.marquee.a.col, st.marquee.b.col)
    const r0 = Math.min(st.marquee.a.row, st.marquee.b.row)
    const r1 = Math.max(st.marquee.a.row, st.marquee.b.row)
    const [x, y] = tileToScreen(view, c0, r0)
    ctx.fillStyle = pal.text
    alpha(ctx, 0.08, () => ctx.fillRect(x, y, (c1 - c0 + 1) * s, (r1 - r0 + 1) * s))
    ctx.strokeStyle = pal.text
    ctx.lineWidth = 1.5
    ctx.setLineDash([5, 4])
    ctx.strokeRect(x + 0.75, y + 0.75, (c1 - c0 + 1) * s - 1.5, (r1 - r0 + 1) * s - 1.5)
    ctx.setLineDash([])
  }

  // issue edges + victims
  for (const ie of st.issueEdges) {
    const [x0, y0, x1, y1] = edgeLine(view, ie.edge)
    ctx.strokeStyle = ie.severity === 'error' ? pal.danger : pal.muted
    ctx.lineWidth = Math.max(3, s * 0.07)
    ctx.lineCap = 'round'
    ctx.beginPath()
    ctx.moveTo(x0, y0)
    ctx.lineTo(x1, y1)
    ctx.stroke()
  }
  const rv = Math.max(4.5, Math.min(14, s * 0.12))
  for (const v of doc.victims) {
    if (v.level !== st.level) continue
    const [x, y] = victimPoint(view, v)
    if (x < -20 || y < -20 || x > size.w + 20 || y > size.h + 20) continue
    if (st.dragVictim === v.id) alpha(ctx, 0.4, () => drawVictimMarker(ctx, v, x, y, rv, theme, pal, true))
    else drawVictimMarker(ctx, v, x, y, rv, theme, pal, st.selectedVictim === v.id)
  }
  if (st.ghost && h?.inside) {
    const [x, y] = victimPoint(view, { col: st.ghost.col, row: st.ghost.row, side: st.ghost.side, wall_pos: { x: st.ghost.x, y: null } })
    alpha(ctx, 0.55, () => drawVictimMarker(ctx, st.ghost!.kind, x, y, rv, theme, pal))
  }

  // issue badges in the top-right corner of affected tiles
  for (const [k, kind] of st.markers) {
    const [c, r] = k.split(',').map(Number)
    const [x, y] = tileToScreen(view, c, r)
    if (x > size.w || y > size.h || x + s < 0 || y + s < 0) continue
    drawBadge(ctx, x + s - 8, y + 8, kind, pal)
  }

  // pulse on the focused issue tile
  let animating = false
  const p = st.pulse
  if (p && p.level === st.level) {
    const t = (st.now - p.at) / PULSE_MS
    if (t >= 0 && t < 1) {
      animating = true
      const [x, y] = tileToScreen(view, p.col, p.row)
      for (let i = 0; i < 3; i++) {
        const k = (t * 3 - i * 0.5) / 1.5
        if (k < 0 || k > 1) continue
        const grow = 4 + k * Math.max(10, s * 0.35)
        ctx.strokeStyle = pal.danger
        alpha(ctx, (1 - k) * 0.9, () => {
          ctx.lineWidth = 3
          ctx.strokeRect(x - grow, y - grow, s + 2 * grow, s + 2 * grow)
        })
      }
      ctx.strokeStyle = pal.danger
      alpha(ctx, 1 - t, () => {
        ctx.lineWidth = 3
        ctx.strokeRect(x + 1.5, y + 1.5, s - 3, s - 3)
      })
    }
  }
  return animating
}
