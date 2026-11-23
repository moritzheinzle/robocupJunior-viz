import { create } from 'zustand'
import type { VisionFrameMeta } from './model'

/** Latest evaluation of the open tab (from the `vision.out` frame meta): per-node timings, ROIs, detection. */
interface MetaState {
  meta: VisionFrameMeta | null
  /** node id -> ms */
  ms: Record<number, number>
  /** node id -> last_info */
  info: Record<number, string>
  set: (m: VisionFrameMeta | null) => void
}

export const asVisionMeta = (m: unknown): VisionFrameMeta | null => {
  const v = m as Partial<VisionFrameMeta> | null
  return v && v.kind === 'vision' && typeof v.w === 'number' ? (v as VisionFrameMeta) : null
}

let last = 0
let pending: VisionFrameMeta | null = null
let timer: ReturnType<typeof setTimeout> | undefined

/** Frames can arrive at 30 Hz; the inspector and node badges only need ~5 Hz. */
export const useVisionMeta = create<MetaState>((set) => ({
  meta: null,
  ms: {},
  info: {},
  set(m) {
    clearTimeout(timer)
    pending = null
    last = 0
    set({
      meta: m,
      ms: m ? Object.fromEntries(m.nodes.map((n) => [n.id, n.ms])) : {},
      info: m ? Object.fromEntries(m.nodes.filter((n) => n.info).map((n) => [n.id, n.info])) : {},
    })
  },
}))

export function pushMeta(raw: unknown): void {
  const m = asVisionMeta(raw)
  if (!m) return
  const now = performance.now()
  const apply = (v: VisionFrameMeta) => {
    last = performance.now()
    useVisionMeta.setState({
      meta: v,
      ms: Object.fromEntries(v.nodes.map((n) => [n.id, n.ms])),
      info: Object.fromEntries(v.nodes.filter((n) => n.info).map((n) => [n.id, n.info])),
    })
  }
  if (now - last >= 200) apply(m)
  else {
    pending = m
    timer ??= setTimeout(() => {
      timer = undefined
      if (pending) apply(pending)
      pending = null
    }, 200)
  }
}

export interface RoiBox {
  x: number
  y: number
  w: number
  h: number
  text: string
  labelY: number
}

/** ROI boxes are in source-frame pixels; the preview picture may have another size, so scale to it. */
export function roiBoxes(meta: VisionFrameMeta, frame: { w: number; h: number }): RoiBox[] {
  const kx = frame.w / (meta.src_w || frame.w)
  const ky = frame.h / (meta.src_h || frame.h)
  return meta.boxes.map((b) => {
    const x = Math.min(b.x0, b.x1) * kx
    const y = Math.min(b.y0, b.y1) * ky
    const w = Math.abs(b.x1 - b.x0) * kx
    const h = Math.abs(b.y1 - b.y0) * ky
    const text = b.label ? `${b.label}${b.conf ? ` ${Math.round(b.conf * 100)}%` : ''}` : ''
    return { x, y, w, h, text, labelY: y < 16 ? y + h + 13 : y - 5 }
  })
}
