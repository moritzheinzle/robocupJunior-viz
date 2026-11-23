import type { components } from '../../api/schema'

export type DetectionMeta = components['schemas']['DetectionMeta']

export interface OverlayBox {
  x: number
  y: number
  w: number
  h: number
  label: string
  conf: number
  /** "happy 92%" or "" when the box carries no label. */
  text: string
  /** Label anchor; flips below the box when the box touches the top edge. */
  labelY: number
}

/** Narrow an unknown frame meta to a detection block (or null). */
export function asDetection(meta: unknown): DetectionMeta | null {
  const m = meta as Partial<DetectionMeta> | null
  return m && m.kind === 'detection' && Array.isArray(m.boxes) ? (m as DetectionMeta) : null
}

/**
 * Detection boxes are in the detector's pixel space (`meta.w x meta.h`, 640x480); the overlay SVG uses the frame's
 * pixel space, so scale. The top-level label/conf is the camera's verdict and goes on the first box when the box
 * has none.
 */
export function overlayBoxes(meta: DetectionMeta, frame: { w: number; h: number }): OverlayBox[] {
  const kx = frame.w / (meta.w || frame.w)
  const ky = frame.h / (meta.h || frame.h)
  return meta.boxes.map((b, i) => {
    const label = b.label || (i === 0 ? meta.label : '')
    const conf = b.label ? b.conf : i === 0 ? meta.conf : 0
    const x = Math.min(b.x0, b.x1) * kx
    const y = Math.min(b.y0, b.y1) * ky
    const w = Math.abs(b.x1 - b.x0) * kx
    const h = Math.abs(b.y1 - b.y0) * ky
    return {
      x,
      y,
      w,
      h,
      label,
      conf,
      text: label ? `${label} ${Math.round(conf * 100)}%` : 'ROI',
      labelY: y < 16 ? y + h + 13 : y - 5,
    }
  })
}
