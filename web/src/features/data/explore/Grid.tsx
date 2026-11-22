import { useVirtualizer } from '@tanstack/react-virtual'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useTheme } from '../../../ds'
import { atlasCache, atlasUrl, rowsCache, type Scope } from './caches'
import { classColor } from './classColor'
import { ensureRows } from './actions'
import { classOrder } from './keymap'
import {
  GRID_GAP,
  GRID_PAD,
  VIEW_CELL,
  atlasCellFor,
  atlasCellRect,
  boxPositions,
  cellRect,
  contentHeight,
  gridLayout,
  pageOf,
  pagesToLoad,
  posAt,
  visibleRange,
} from './gridMath'
import { boxSelect, clickSelect, emptySelection } from './selection'
import { classesKey, useExplore } from './store'
import s from './Explore.module.css'

export type Tint = 'ok' | 'bad' | null

export interface GridProps {
  /** Hook for the ONNX tester: a subtle tinted border per sample position (not wired yet). */
  tint?: (pos: number) => Tint
  onOpen: (pos: number) => void
}

interface Colors {
  text: string
  bg: string
  raised: string
  strong: string
  danger: string
}

function readColors(): Colors {
  const cs = getComputedStyle(document.documentElement)
  const v = (n: string) => cs.getPropertyValue(n).trim()
  return { text: v('--text'), bg: v('--bg'), raised: v('--raised'), strong: v('--border-strong'), danger: v('--danger') }
}

const DRAG_THRESHOLD = 4

/** The thumbnail grid: one sticky canvas that draws only the visible cells from decoded atlas pages. */
export function Grid({ tint, onOpen }: GridProps) {
  const theme = useTheme()
  const dataset = useExplore((x) => x.dataset)
  const info = useExplore((x) => x.info)
  const classes = useExplore((x) => x.classes)
  const q = useExplore((x) => x.q)
  const view = useExplore((x) => x.view)
  const total = useExplore((x) => x.total)

  const scroller = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const tagEl = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })

  const rev = info?.rev ?? ''
  const scope = useMemo<Scope | null>(() => (dataset && info ? { name: dataset, rev, classes: classesKey(classes), q } : null), [dataset, info, rev, classes, q])
  const order = useMemo(() => classOrder(info?.classes), [info?.classes])
  const native = info?.size ? Math.max(...info.size) : null
  const atlasCell = atlasCellFor(native, view)
  const cssCell = VIEW_CELL[view]
  const layout = useMemo(() => gridLayout(size.w, cssCell, total), [size.w, cssCell, total])

  // Everything the draw function reads lives in one ref so the rAF callback is stable.
  const live = useRef({ scope, order, atlasCell, layout, theme, tint, size, colors: null as Colors | null, hover: -1, box: null as null | { a: { x: number; y: number }; b: { x: number; y: number } }, wantSig: '' })
  live.current.scope = scope
  live.current.order = order
  live.current.atlasCell = atlasCell
  live.current.layout = layout
  live.current.theme = theme
  live.current.tint = tint
  live.current.size = size

  const raf = useRef(0)
  const draw = useCallback(() => {
    raf.current = 0
    const el = scroller.current
    const cv = canvas.current
    const L = live.current
    if (!el || !cv || !L.scope) return
    const ctx = cv.getContext('2d')
    if (!ctx) return
    const dpr = window.devicePixelRatio || 1
    const { w, h } = L.size
    if (w === 0 || h === 0) return
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr)
      cv.height = Math.round(h * dpr)
    }
    L.colors ??= readColors()
    const C = L.colors
    const { sel } = useExplore.getState()
    const top = el.scrollTop
    const lay = L.layout
    const [first, last] = visibleRange(lay, top, h)

    // Ask for the pages around the viewport (priority: visible, then one page of overscan each side).
    const pages = pagesToLoad(first, last, lay.total, 1)
    const sig = `${L.scope.name}|${L.scope.rev}|${L.scope.classes}|${L.scope.q}|${L.atlasCell}|${pages.join(',')}`
    if (sig !== L.wantSig) {
      L.wantSig = sig
      atlasCache.want(pages.map((p) => ({ key: atlasCache.key(L.scope!, L.atlasCell, p), url: atlasUrl(L.scope!, p, L.atlasCell) })))
      for (const p of pages) if (!rowsCache.peek(L.scope, p)) ensureRows(L.scope, p).catch(() => undefined)
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)
    ctx.imageSmoothingEnabled = false
    let drawn = 0
    for (let pos = first; pos <= last; pos++) {
      const r = cellRect(lay, pos)
      const y = r.y - top
      const a = atlasCellRect(pos, L.atlasCell)
      const page = atlasCache.get(atlasCache.key(L.scope, L.atlasCell, a.page))
      if (page) {
        const rr = atlasCellRect(pos, page.cell || L.atlasCell, page.cols)
        ctx.imageSmoothingEnabled = r.w * dpr < rr.size
        ctx.drawImage(page.bitmap, rr.sx, rr.sy, rr.size, rr.size, r.x, y, r.w, r.h)
        drawn++
      } else {
        ctx.fillStyle = C.raised
        ctx.fillRect(r.x, y, r.w, r.h)
      }
      const row = rowsCache.peek(L.scope, pageOf(pos))?.[pos - pageOf(pos) * 256]
      if (row) {
        ctx.fillStyle = classColor(L.order, row.label, L.theme)
        ctx.beginPath()
        ctx.arc(r.x + 7, y + r.h - 7, 3.5, 0, Math.PI * 2)
        ctx.fill()
        ctx.lineWidth = 1.5
        ctx.strokeStyle = C.bg
        ctx.stroke()
      }
      const t = L.tint?.(pos)
      if (t) {
        ctx.lineWidth = 2
        ctx.strokeStyle = t === 'bad' ? C.danger : C.strong
        ctx.strokeRect(r.x + 1, y + 1, r.w - 2, r.h - 2)
      }
      if (sel.set.has(pos)) {
        ctx.lineWidth = 2
        ctx.strokeStyle = C.text
        ctx.strokeRect(r.x - 2, y - 2, r.w + 4, r.h + 4)
        ctx.lineWidth = 1
        ctx.strokeStyle = C.bg
        ctx.strokeRect(r.x - 3.5, y - 3.5, r.w + 7, r.h + 7)
        // check badge
        ctx.fillStyle = C.text
        ctx.beginPath()
        ctx.arc(r.x + 9, y + 9, 6.5, 0, Math.PI * 2)
        ctx.fill()
        ctx.strokeStyle = C.bg
        ctx.lineWidth = 1.6
        ctx.beginPath()
        ctx.moveTo(r.x + 6, y + 9.2)
        ctx.lineTo(r.x + 8.3, y + 11.5)
        ctx.lineTo(r.x + 12.2, y + 6.8)
        ctx.stroke()
      }
      if (pos === sel.focus && document.activeElement === el) {
        ctx.lineWidth = 1
        ctx.strokeStyle = C.text
        ctx.setLineDash([3, 3])
        ctx.strokeRect(r.x - 4.5, y - 4.5, r.w + 9, r.h + 9)
        ctx.setLineDash([])
      }
    }
    if (L.box) {
      const bx = Math.min(L.box.a.x, L.box.b.x)
      const by = Math.min(L.box.a.y, L.box.b.y) - top
      const bw = Math.abs(L.box.a.x - L.box.b.x)
      const bh = Math.abs(L.box.a.y - L.box.b.y)
      ctx.globalAlpha = 0.1
      ctx.fillStyle = C.text
      ctx.fillRect(bx, by, bw, bh)
      ctx.globalAlpha = 0.6
      ctx.lineWidth = 1
      ctx.strokeStyle = C.text
      ctx.strokeRect(bx + 0.5, by + 0.5, bw, bh)
      ctx.globalAlpha = 1
    }

    // class tag of the hovered cell
    const tag = tagEl.current
    if (tag) {
      const hp = L.hover
      const row = hp >= 0 ? rowsCache.peek(L.scope, pageOf(hp))?.[hp - pageOf(hp) * 256] : undefined
      if (hp >= 0 && row) {
        const r = cellRect(lay, hp)
        tag.textContent = row.label
        tag.style.display = 'block'
        tag.style.transform = `translate(${r.x}px, ${r.y - top + r.h + 4}px)`
      } else tag.style.display = 'none'
    }
    el.dataset.drawn = String(drawn)
  }, [])

  const schedule = useCallback(() => {
    if (!raf.current) raf.current = requestAnimationFrame(draw)
  }, [draw])

  const virtualizer = useVirtualizer({
    count: layout.rows,
    getScrollElement: () => scroller.current,
    estimateSize: () => cssCell,
    gap: GRID_GAP,
    paddingStart: GRID_PAD,
    paddingEnd: GRID_PAD,
    overscan: 2,
    onChange: () => schedule(),
  })
  useEffect(() => virtualizer.measure(), [virtualizer, cssCell, layout.rows])

  // viewport size
  useEffect(() => {
    const el = scroller.current
    if (!el) return
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    setSize({ w: el.clientWidth, h: el.clientHeight })
    return () => ro.disconnect()
  }, [])

  useEffect(() => useExplore.getState().setCols(layout.cols), [layout.cols])

  // scroll back to the top when the content changes identity (dataset, filter, view)
  const identity = `${dataset}|${classesKey(classes)}|${q}|${view}`
  useEffect(() => {
    if (scroller.current) scroller.current.scrollTop = 0
    live.current.wantSig = ''
    live.current.hover = -1
  }, [identity])

  // redraw on state/cache changes
  useEffect(() => {
    live.current.colors = null
    schedule()
  }, [theme, scope, atlasCell, layout, tint, size, schedule])
  useEffect(() => {
    const offs = [atlasCache.subscribe(schedule), rowsCache.subscribe(schedule), useExplore.subscribe((s, p) => (s.sel !== p.sel ? schedule() : undefined))]
    return () => {
      offs.forEach((o) => o())
      cancelAnimationFrame(raf.current)
      raf.current = 0
    }
  }, [schedule])
  useEffect(() => {
    const el = scroller.current
    const onFocus = () => schedule()
    el?.addEventListener('focus', onFocus)
    el?.addEventListener('blur', onFocus)
    return () => {
      el?.removeEventListener('focus', onFocus)
      el?.removeEventListener('blur', onFocus)
    }
  }, [schedule])

  // keep the keyboard focus cell in view
  useEffect(
    () =>
      useExplore.subscribe((st, prev) => {
        const el = scroller.current
        if (!el || st.sel.focus == null || st.sel.focus === prev.sel.focus) return
        const r = cellRect(live.current.layout, st.sel.focus)
        const m = GRID_PAD
        if (r.y - m < el.scrollTop) el.scrollTop = Math.max(0, r.y - m)
        else if (r.y + r.h + m > el.scrollTop + el.clientHeight) el.scrollTop = r.y + r.h + m - el.clientHeight
      }),
    [],
  )

  // ---- pointer interaction ----
  const drag = useRef<null | { start: { x: number; y: number }; mods: { shift: boolean; mod: boolean }; base: ReadonlySet<number>; active: boolean; pointer: { cx: number; cy: number }; timer: number }>(null)

  const point = (cx: number, cy: number) => {
    const rect = canvas.current!.getBoundingClientRect()
    return { x: cx - rect.left, y: cy - rect.top + scroller.current!.scrollTop }
  }

  const updateBox = (cx: number, cy: number) => {
    const d = drag.current
    if (!d) return
    const p = point(cx, cy)
    live.current.box = { a: d.start, b: p }
    const hit = boxPositions(live.current.layout, d.start, p)
    useExplore.getState().setSel(boxSelect(d.base, hit, d.mods.shift || d.mods.mod))
    schedule()
  }

  const autoScroll = () => {
    const d = drag.current
    const el = scroller.current
    if (!d?.active || !el) return
    const rect = el.getBoundingClientRect()
    const dy = d.pointer.cy < rect.top + 28 ? -(rect.top + 28 - d.pointer.cy) : d.pointer.cy > rect.bottom - 28 ? d.pointer.cy - (rect.bottom - 28) : 0
    if (dy) {
      el.scrollTop += Math.max(-40, Math.min(40, dy / 2))
      updateBox(d.pointer.cx, d.pointer.cy)
    }
    d.timer = requestAnimationFrame(autoScroll)
  }

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return
    scroller.current?.focus({ preventScroll: true })
    canvas.current?.setPointerCapture(e.pointerId)
    const st = useExplore.getState()
    drag.current = {
      start: point(e.clientX, e.clientY),
      mods: { shift: e.shiftKey, mod: e.ctrlKey || e.metaKey },
      base: st.sel.set,
      active: false,
      pointer: { cx: e.clientX, cy: e.clientY },
      timer: 0,
    }
  }

  const hoverAt = (cx: number, cy: number) => {
    const p = point(cx, cy)
    const pos = posAt(live.current.layout, p.x, p.y)
    if (pos !== live.current.hover) {
      live.current.hover = pos
      canvas.current!.style.cursor = pos >= 0 ? 'pointer' : 'default'
      schedule()
    }
  }

  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current
    if (!d) return hoverAt(e.clientX, e.clientY)
    d.pointer = { cx: e.clientX, cy: e.clientY }
    const p = point(e.clientX, e.clientY)
    if (!d.active && Math.hypot(p.x - d.start.x, p.y - d.start.y) > DRAG_THRESHOLD) {
      d.active = true
      live.current.hover = -1
      d.timer = requestAnimationFrame(autoScroll)
    }
    if (d.active) updateBox(e.clientX, e.clientY)
  }

  const endDrag = (e: React.PointerEvent, cancelled: boolean) => {
    const d = drag.current
    drag.current = null
    if (!d) return
    cancelAnimationFrame(d.timer)
    live.current.box = null
    if (d.active) return schedule()
    if (cancelled) return
    const pos = posAt(live.current.layout, d.start.x, d.start.y)
    const st = useExplore.getState()
    if (pos >= 0) st.setSel(clickSelect(st.sel, pos, d.mods))
    else if (!d.mods.mod && !d.mods.shift) st.setSel({ ...emptySelection, focus: st.sel.focus })
    schedule()
    void e
  }

  return (
    <div
      ref={scroller}
      className={s.scroller}
      tabIndex={0}
      role="grid"
      aria-label="Samples"
      aria-rowcount={layout.rows}
      aria-colcount={layout.cols}
      data-testid="explore-grid"
      data-total={total}
      data-cols={layout.cols}
      data-pitch={layout.pitch}
      data-pad={GRID_PAD}
      data-padx={layout.padX}
      onScroll={() => {
        schedule()
      }}
    >
      <div className={s.inner} style={{ height: contentHeight(layout) }}>
        <div className={s.sticky} style={{ height: size.h || '100%' }}>
          <canvas
            ref={canvas}
            className={s.canvas}
            style={{ width: size.w, height: size.h }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={(e) => endDrag(e, false)}
            onPointerCancel={(e) => endDrag(e, true)}
            onPointerLeave={() => {
              if (!drag.current) {
                live.current.hover = -1
                schedule()
              }
            }}
            onDoubleClick={(e) => {
              const p = point(e.clientX, e.clientY)
              const pos = posAt(live.current.layout, p.x, p.y)
              if (pos >= 0) onOpen(pos)
            }}
          />
          <div ref={tagEl} className={s.tag} />
        </div>
      </div>
    </div>
  )
}
