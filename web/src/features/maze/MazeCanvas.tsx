import { useEffect, useMemo, useRef, useState } from 'react'
import { useTheme } from '../../ds'
import { fitView, readMapPalette, zoomAt, type View } from '../arena/map/draw'
import { drawEditor } from './draw'
import { tileAt } from './edit'
import { focusTile, markersForLevel } from './focus'
import { hitTest, victimFraction, type Hit } from './hit'
import { docToMapModel } from './mapModel'
import { selectDoc, useMaze } from './store'
import { startSession, type Mods, type Session } from './tools'
import { sideEdge } from './edit'
import { makeVictim } from './victims'
import { FIT_EVENT } from './ui'
import s from './MazeCanvas.module.css'

const CURSORS: Record<string, string> = {
  select: 'default', wall: 'crosshair', paint: 'crosshair', victim: 'crosshair', start: 'crosshair',
  checkpoint: 'crosshair', ramp: 'crosshair', feature: 'crosshair', erase: 'crosshair',
}

const sameHit = (a: Hit | null, b: Hit | null): boolean =>
  !!a && !!b && a.inside === b.inside && a.col === b.col && a.row === b.row && a.side === b.side &&
  a.edge?.o === b.edge?.o && a.edge?.col === b.edge?.col && a.edge?.row === b.edge?.row

/** Interactive maze canvas: Arena base map + editing overlays, DPR-aware, pan/zoom/fit. */
export function MazeCanvas() {
  const doc = useMaze(selectDoc)!
  const level = useMaze((m) => m.level)
  const tool = useMaze((m) => m.tool)
  const hover = useMaze((m) => m.hover)
  const selection = useMaze((m) => m.selection)
  const issues = useMaze((m) => m.issues)
  const pulse = useMaze((m) => m.pulse)
  const loadId = useMaze((m) => m.loadId)
  const victimKind = useMaze((m) => m.victimKind)
  const rings = useMaze((m) => m.rings)
  const ringCount = useMaze((m) => m.ringCount)
  const theme = useTheme()

  const root = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0, dpr: 1 })
  const [view, setView] = useState<View | null>(null)
  const [, force] = useState(0)
  const viewRef = useRef<View | null>(null)
  viewRef.current = view
  const manual = useRef(false)
  const session = useRef<Session | null>(null)
  const pan = useRef<{ x: number; y: number } | null>(null)
  const space = useRef(false)
  const lastLoad = useRef(-1)
  const lastPulse = useRef(0)
  const raf = useRef(0)

  // measure (also when the device pixel ratio changes, e.g. dragging the window to another screen)
  useEffect(() => {
    const el = root.current!
    const measure = () => {
      const r = el.getBoundingClientRect()
      setSize({ w: Math.round(r.width), h: Math.round(r.height), dpr: window.devicePixelRatio || 1 })
    }
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    const mq = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`)
    mq.addEventListener?.('change', measure)
    measure()
    return () => {
      ro.disconnect()
      mq.removeEventListener?.('change', measure)
    }
  }, [])

  // fit by default: on first layout, on every load, on a new grid size and on pane resize until the user pans/zooms
  const gridKey = `${doc.cols}x${doc.rows}`
  const lastGrid = useRef(gridKey)
  useEffect(() => {
    if (size.w < 2) return
    if (lastLoad.current !== loadId || lastGrid.current !== gridKey) {
      lastLoad.current = loadId
      lastGrid.current = gridKey
      manual.current = false
    }
    if (!manual.current) setView(fitView(doc, size.w, size.h, 40))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadId, gridKey, size.w, size.h])

  // focus a tile on request (issue click): zoom in and centre
  useEffect(() => {
    if (!pulse || pulse.at === lastPulse.current || !viewRef.current || size.w < 2) return
    lastPulse.current = pulse.at
    manual.current = true
    setView(focusTile(viewRef.current, size, pulse.col, pulse.row))
  }, [pulse, size])

  const model = useMemo(() => docToMapModel(doc, level), [doc, level])
  const markers = useMemo(() => markersForLevel(issues, level), [issues, level])
  const issueEdges = useMemo(
    () => issues.filter((i) => i.level === level && i.side).map((i) => ({ edge: sideEdge(i.col, i.row, i.side!), severity: i.severity })),
    [issues, level],
  )

  const ghost = useMemo(() => {
    if (tool !== 'victim' || !hover?.inside) return null
    const t = tileAt(doc, level, hover.col, hover.row)
    if (!t?.walls[hover.side]) return null
    const x = victimFraction(hover, hover.side)
    const kind = makeVictim('ghost', { level, col: hover.col, row: hover.row, side: hover.side, x }, { kind: victimKind, rings: rings.slice(0, ringCount) })
    return { side: hover.side, x, col: hover.col, row: hover.row, kind }
  }, [tool, hover, doc, level, victimKind, rings, ringCount])

  const paint = () => {
    cancelAnimationFrame(raf.current)
    const cv = canvas.current
    const v = viewRef.current
    if (!cv || !v || size.w < 2) return
    const w = Math.round(size.w * size.dpr)
    const h = Math.round(size.h * size.dpr)
    if (cv.width !== w || cv.height !== h) {
      cv.width = w
      cv.height = h
    }
    const ctx = cv.getContext('2d')!
    ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0)
    const sess = session.current
    const anim = drawEditor(ctx, doc, model, v, size, {
      theme,
      palette: readMapPalette(root.current!),
      level,
      tool,
      hover,
      selection: selection.level === level ? selection.tiles : [],
      selectedVictim: selection.level === level ? selection.victim : null,
      marquee: sess?.marquee ?? null,
      markers,
      issueEdges,
      pulse,
      now: performance.now(),
      ghost: sess?.dragVictim ? null : ghost,
      dragVictim: null,
    })
    cv.dataset.painted = String((Number(cv.dataset.painted) || 0) + 1)
    if (anim) raf.current = requestAnimationFrame(paint)
  }
  // redraw on any input change; the rAF loop only runs while the pulse animates
  useEffect(() => {
    paint()
    return () => cancelAnimationFrame(raf.current)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  })

  // space pans with the left button; wheel zooms
  useEffect(() => {
    const el = root.current!
    const editable = (t: EventTarget | null) => {
      const n = (t as HTMLElement | null)?.tagName
      return n === 'INPUT' || n === 'TEXTAREA' || n === 'SELECT' || (t as HTMLElement | null)?.isContentEditable
    }
    const kd = (e: KeyboardEvent) => {
      if (e.code === 'Space' && !editable(e.target) && !e.repeat && el.matches(':hover')) {
        space.current = true
        e.preventDefault()
        el.style.cursor = 'grab'
      }
    }
    const ku = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        space.current = false
        el.style.cursor = ''
      }
    }
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      manual.current = true
      const r = el.getBoundingClientRect()
      const f = Math.exp(-Math.max(-3, Math.min(3, e.deltaY / 100)) * 0.18)
      setView((v) => (v ? zoomAt(v, e.clientX - r.left, e.clientY - r.top, f) : v))
    }
    window.addEventListener('keydown', kd)
    window.addEventListener('keyup', ku)
    el.addEventListener('wheel', wheel, { passive: false })
    return () => {
      window.removeEventListener('keydown', kd)
      window.removeEventListener('keyup', ku)
      el.removeEventListener('wheel', wheel)
    }
  }, [])

  const local = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = root.current!.getBoundingClientRect()
    return [e.clientX - r.left, e.clientY - r.top]
  }
  const mods = (e: { shiftKey: boolean; altKey: boolean }): Mods => ({ shift: e.shiftKey, alt: e.altKey })

  const onPointerDown = (e: React.PointerEvent) => {
    const el = root.current!
    el.focus({ preventScroll: true })
    el.setPointerCapture(e.pointerId)
    if (e.button === 1 || (e.button === 0 && space.current)) {
      pan.current = { x: e.clientX, y: e.clientY }
      manual.current = true
      el.style.cursor = 'grabbing'
      e.preventDefault()
      return
    }
    if (e.button !== 0 && e.button !== 2) return
    const v = viewRef.current
    if (!v) return
    session.current = startSession(tool, e.button === 2, () => viewRef.current!, local(e), mods(e))
    force((n) => n + 1)
  }

  const onPointerMove = (e: React.PointerEvent) => {
    if (pan.current) {
      const dx = e.clientX - pan.current.x
      const dy = e.clientY - pan.current.y
      pan.current = { x: e.clientX, y: e.clientY }
      setView((v) => (v ? { ...v, ox: v.ox + dx, oy: v.oy + dy } : v))
      return
    }
    const v = viewRef.current
    if (!v) return
    const p = local(e)
    const h = hitTest(v, doc, p[0], p[1])
    const prev = useMaze.getState().hover
    if (!sameHit(prev, h)) useMaze.getState().setHover(h)
    if (session.current) {
      session.current.move(p, mods(e))
      force((n) => n + 1)
    }
  }

  const end = (e: React.PointerEvent) => {
    if (pan.current) {
      pan.current = null
      root.current!.style.cursor = space.current ? 'grab' : ''
    }
    if (session.current) {
      session.current.up()
      session.current = null
      force((n) => n + 1)
    }
    if (e.type === 'pointercancel') useMaze.getState().setHover(null)
  }

  const refit = () => {
    manual.current = false
    if (size.w > 1) setView(fitView(doc, size.w, size.h, 40))
  }
  const refitRef = useRef(refit)
  refitRef.current = refit
  useEffect(() => {
    const fn = () => refitRef.current()
    window.addEventListener(FIT_EVENT, fn)
    return () => window.removeEventListener(FIT_EVENT, fn)
  }, [])

  return (
    <div
      ref={root}
      className={s.root}
      tabIndex={0}
      data-testid="maze-canvas"
      data-scale={view ? view.scale.toFixed(2) : undefined}
      data-ox={view ? view.ox.toFixed(2) : undefined}
      data-oy={view ? view.oy.toFixed(2) : undefined}
      style={{ cursor: CURSORS[tool] }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={end}
      onPointerCancel={end}
      onPointerLeave={() => !session.current && useMaze.getState().setHover(null)}
      onContextMenu={(e) => e.preventDefault()}
      onDoubleClick={(e) => {
        if (e.button === 0 && (tool === 'select' || !useMaze.getState().hover?.inside)) refit()
      }}
    >
      <canvas ref={canvas} className={s.canvas} style={{ width: size.w, height: size.h }} />
      <button type="button" className={s.fit} onClick={refit} aria-label="Fit to view" title="Fit to view (0, or double-click)">
        {view ? `${Math.round(view.scale)} px` : 'Fit'}
      </button>
    </div>
  )
}
