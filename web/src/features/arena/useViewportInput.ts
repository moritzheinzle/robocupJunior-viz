import { useEffect, type RefObject } from 'react'
import { sendInput } from '../../ws/input'

/**
 * Mouse input for the 3D viewport: left-drag orbits, right-drag or Shift-drag pans, the wheel zooms.
 * Deltas are accumulated and flushed once per animation frame (orbit/pan in CSS pixels, zoom in wheel notches,
 * positive = zoom in).
 */
export function useViewportInput(ref: RefObject<HTMLElement | null>, onPress?: () => void): void {
  useEffect(() => {
    const el = ref.current
    if (!el) return
    let drag: { x: number; y: number; pan: boolean } | null = null
    const acc = { dx: 0, dy: 0, pan: false, zoom: 0 }
    let raf = 0
    const flush = () => {
      raf = 0
      if (acc.dx || acc.dy) sendInput({ t: acc.pan ? 'input.pan' : 'input.orbit', dx: acc.dx, dy: acc.dy })
      if (acc.zoom) sendInput({ t: 'input.zoom', dy: acc.zoom })
      acc.dx = acc.dy = acc.zoom = 0
    }
    const sched = () => {
      if (!raf) raf = requestAnimationFrame(flush)
    }
    const down = (e: PointerEvent) => {
      el.setPointerCapture(e.pointerId)
      onPress?.()
      drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }
    }
    const move = (e: PointerEvent) => {
      if (!drag) return
      // a mode switch mid-gesture must not smear the accumulated delta over the other kind
      if (acc.pan !== drag.pan && (acc.dx || acc.dy)) flush()
      acc.pan = drag.pan
      acc.dx += e.clientX - drag.x
      acc.dy += e.clientY - drag.y
      drag.x = e.clientX
      drag.y = e.clientY
      sched()
    }
    const up = () => {
      drag = null
    }
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const px = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY
      acc.zoom -= Math.max(-3, Math.min(3, px / 100))
      sched()
    }
    const menu = (e: Event) => e.preventDefault()
    el.addEventListener('pointerdown', down)
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
    el.addEventListener('wheel', wheel, { passive: false })
    el.addEventListener('contextmenu', menu)
    return () => {
      cancelAnimationFrame(raf)
      el.removeEventListener('pointerdown', down)
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
      el.removeEventListener('wheel', wheel)
      el.removeEventListener('contextmenu', menu)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ref])
}
