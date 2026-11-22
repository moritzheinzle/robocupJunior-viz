/** Pure geometry of the Explore grid and of the atlas pages it draws from (no DOM). */

export const ATLAS_PAGE = 256
export const ATLAS_COLS = 16

export type ViewSize = 'S' | 'M' | 'L'
/** Display size of one thumbnail in CSS px. */
export const VIEW_CELL: Record<ViewSize, number> = { S: 56, M: 80, L: 112 }
export const GRID_GAP = 6
export const GRID_PAD = 12

/** Atlas page that holds filtered position `pos`. */
export const pageOf = (pos: number, pageSize = ATLAS_PAGE): number => Math.floor(pos / pageSize)

export interface AtlasCellRect {
  page: number
  /** Index inside its page. */
  index: number
  /** Source rect inside the page's atlas PNG, in atlas px. */
  sx: number
  sy: number
  size: number
}

/** Where sample `pos` sits: its page and the cell rect inside that page's atlas (`cell` = atlas cell px, `cols` = X-Atlas-Cols). */
export function atlasCellRect(pos: number, cell: number, cols = ATLAS_COLS, pageSize = ATLAS_PAGE): AtlasCellRect {
  const page = pageOf(pos, pageSize)
  const index = pos - page * pageSize
  return { page, index, sx: (index % cols) * cell, sy: Math.floor(index / cols) * cell, size: cell }
}

/** Atlas cell px to request: native resolution for small datasets (crisp), capped per view size for big images. */
export function atlasCellFor(nativeMaxSide: number | null | undefined, view: ViewSize): number {
  const cap = { S: 64, M: 96, L: 128 }[view]
  if (!nativeMaxSide || nativeMaxSide <= 0) return cap
  if (nativeMaxSide <= 64) return Math.max(8, Math.round(nativeMaxSide))
  return cap
}

export function pageCount(total: number, pageSize = ATLAS_PAGE): number {
  return Math.ceil(total / pageSize)
}

/** Pages to have loaded for the visible positions `[first, last]`: visible pages first (in order), then one page of overscan each side. */
export function pagesToLoad(first: number, last: number, total: number, overscan = 1, pageSize = ATLAS_PAGE): number[] {
  if (total <= 0 || last < first) return []
  const n = pageCount(total, pageSize)
  const p0 = Math.max(0, pageOf(first, pageSize))
  const p1 = Math.min(n - 1, pageOf(Math.min(last, total - 1), pageSize))
  const out: number[] = []
  for (let p = p0; p <= p1; p++) out.push(p)
  for (let k = 1; k <= overscan; k++) {
    if (p1 + k < n) out.push(p1 + k)
    if (p0 - k >= 0) out.push(p0 - k)
  }
  return out
}

export interface GridLayout {
  cols: number
  cell: number
  gap: number
  pad: number
  /** Horizontal offset that centres the columns. */
  padX: number
  /** Distance between two row (or column) origins. */
  pitch: number
  rows: number
  total: number
}

export function gridLayout(width: number, cell: number, total: number, gap = GRID_GAP, pad = GRID_PAD): GridLayout {
  const pitch = cell + gap
  const cols = Math.max(1, Math.floor((width - 2 * pad + gap) / pitch))
  const padX = Math.max(pad, Math.floor((width - (cols * pitch - gap)) / 2))
  return { cols, cell, gap, pad, padX, pitch, rows: Math.ceil(total / cols), total }
}

export const contentHeight = (l: GridLayout): number => l.rows * l.pitch - (l.rows ? l.gap : 0) + 2 * l.pad

export interface Rect {
  x: number
  y: number
  w: number
  h: number
}

/** Cell rect of `pos` in content coordinates (scroll offset not applied). */
export function cellRect(l: GridLayout, pos: number): Rect {
  return { x: l.padX + (pos % l.cols) * l.pitch, y: l.pad + Math.floor(pos / l.cols) * l.pitch, w: l.cell, h: l.cell }
}

/** Sample under a content-space point, or -1 when on a gap, the padding or past the last sample. */
export function posAt(l: GridLayout, x: number, y: number): number {
  const cx = x - l.padX
  const cy = y - l.pad
  if (cx < 0 || cy < 0) return -1
  const col = Math.floor(cx / l.pitch)
  const row = Math.floor(cy / l.pitch)
  if (col >= l.cols || cx - col * l.pitch >= l.cell || cy - row * l.pitch >= l.cell) return -1
  const pos = row * l.cols + col
  return pos < l.total ? pos : -1
}

/** First and last position in the rows that intersect the viewport `[top, top + height)`. */
export function visibleRange(l: GridLayout, top: number, height: number): [number, number] {
  if (l.total === 0) return [0, -1]
  const r0 = Math.max(0, Math.floor((top - l.pad) / l.pitch))
  const r1 = Math.min(l.rows - 1, Math.floor((top + height - l.pad) / l.pitch))
  return [r0 * l.cols, Math.min(l.total - 1, (r1 + 1) * l.cols - 1)]
}

/** Samples whose cell intersects the (content-space) rectangle spanned by two corner points. */
export function boxPositions(l: GridLayout, a: { x: number; y: number }, b: { x: number; y: number }): number[] {
  const x0 = Math.min(a.x, b.x) - l.padX
  const x1 = Math.max(a.x, b.x) - l.padX
  const y0 = Math.min(a.y, b.y) - l.pad
  const y1 = Math.max(a.y, b.y) - l.pad
  // A cell [k*pitch, k*pitch + cell) intersects [x0, x1] when k*pitch + cell > x0 and k*pitch <= x1.
  const c0 = Math.max(0, Math.floor((x0 - l.cell) / l.pitch) + 1)
  const c1 = Math.min(l.cols - 1, Math.floor(x1 / l.pitch))
  const r0 = Math.max(0, Math.floor((y0 - l.cell) / l.pitch) + 1)
  const r1 = Math.min(l.rows - 1, Math.floor(y1 / l.pitch))
  const out: number[] = []
  for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) if (r * l.cols + c < l.total) out.push(r * l.cols + c)
  return out
}

/** Focus target for an arrow key (`dx`, `dy` in cells), clamped to `[0, total)`. A vertical move with no row there stays put. */
export function moveFocusPos(l: Pick<GridLayout, 'cols' | 'total'>, from: number | null, dx: number, dy: number): number {
  if (l.total === 0) return -1
  if (from == null || from < 0) return 0
  const next = from + dx + dy * l.cols
  if (dy !== 0 && (next < 0 || next >= l.total)) return from
  return Math.max(0, Math.min(l.total - 1, next))
}
