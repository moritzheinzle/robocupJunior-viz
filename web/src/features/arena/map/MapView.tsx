import { useQuery } from '@tanstack/react-query'
import { Maximize } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type { components } from '../../../api/schema'
import { IconButton, Segmented, useTheme } from '../../../ds'
import { useTopic } from '../../../ws/topics'
import { drawMap, fitView, zoomAt, type MapPalette, type View } from './draw'
import { buildMapModel, floorAtHeight, type MazeDoc } from './model'
import s from './MapView.module.css'

type ArenaMap = components['schemas']['ArenaMap']
type ArenaState = components['schemas']['ArenaState']

function readPalette(el: HTMLElement): MapPalette {
  const cs = getComputedStyle(el)
  const v = (n: string) => cs.getPropertyValue(n).trim()
  return { bg: v('--surface'), text: v('--text'), muted: v('--text-muted'), danger: v('--danger') }
}

/** Client-side 2D map: the maze document, the SLAM overlay from `arena.map` and the robot pose from `arena.state`. */
export function MapView({ showOverlay = true }: { showOverlay?: boolean }) {
  const map = useTopic<ArenaMap>('arena.map')
  const pose = useTopic<ArenaState, ArenaState['pose'] | undefined>('arena.state', (st) => st?.pose)
  const theme = useTheme()
  const rev = map?.maze_rev ?? 0
  const { data: doc } = useQuery({
    queryKey: ['arena', 'maze', rev],
    queryFn: async () => {
      const { data, error } = await api.GET('/api/arena/maze')
      if (error || !data) throw new Error('failed to load /api/arena/maze')
      return data as unknown as MazeDoc
    },
    staleTime: Infinity,
  })
  const model = useMemo(() => (doc ? buildMapModel(doc) : null), [doc])

  const root = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0, dpr: 1 })
  const [view, setView] = useState<View | null>(null)
  const [floor, setFloor] = useState(0)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    const el = root.current!
    const measure = () => {
      const r = el.getBoundingClientRect()
      setSize({ w: Math.round(r.width), h: Math.round(r.height), dpr: window.devicePixelRatio || 1 })
    }
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    measure()
    return () => ro.disconnect()
  }, [])

  // fit on first layout and whenever the maze changes
  // refit on maze change and pane resize until the user pans or zooms by hand
  const manual = useRef(false)
  const fitted = useRef<unknown>(null)
  useEffect(() => {
    if (!model || size.w < 2) return
    if (fitted.current !== model) {
      fitted.current = model
      manual.current = false
    }
    if (!manual.current) setView(fitView(model, size.w, size.h))
  }, [model, size.w, size.h])

  const robotFloor = model && pose ? floorAtHeight(model, pose.y) : 0
  // an out-of-range floor selection (new maze) falls back to the ground floor
  const activeFloor = model?.floors.some((f) => f.level === floor) ? floor : 0

  useEffect(() => {
    const cv = canvas.current
    if (!cv || !model || !view || size.w < 2) return
    const w = Math.round(size.w * size.dpr)
    const h = Math.round(size.h * size.dpr)
    if (cv.width !== w || cv.height !== h) {
      cv.width = w
      cv.height = h
    }
    const ctx = cv.getContext('2d')!
    ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0)
    drawMap(
      ctx,
      model,
      view,
      size,
      map ?? null,
      pose ? { x: pose.x, z: pose.z, yawDeg: pose.yaw_deg, floor: robotFloor } : null,
      { theme, palette: readPalette(root.current!), floor: activeFloor, showOverlay },
    )
    setReady(true)
  }, [model, view, size, map, pose, theme, robotFloor, activeFloor, showOverlay])

  // pan with a drag, zoom with the wheel (non-passive so the page does not scroll)
  useEffect(() => {
    const el = root.current!
    let drag: { x: number; y: number } | null = null
    const down = (e: PointerEvent) => {
      el.setPointerCapture(e.pointerId)
      drag = { x: e.clientX, y: e.clientY }
      manual.current = true
    }
    const move = (e: PointerEvent) => {
      if (!drag) return
      const dx = e.clientX - drag.x
      const dy = e.clientY - drag.y
      drag = { x: e.clientX, y: e.clientY }
      setView((v) => (v ? { ...v, ox: v.ox + dx, oy: v.oy + dy } : v))
    }
    const up = () => {
      drag = null
    }
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      manual.current = true
      const r = el.getBoundingClientRect()
      const f = Math.exp(-Math.max(-3, Math.min(3, e.deltaY / 100)) * 0.18)
      setView((v) => (v ? zoomAt(v, e.clientX - r.left, e.clientY - r.top, f) : v))
    }
    el.addEventListener('pointerdown', down)
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
    el.addEventListener('wheel', wheel, { passive: false })
    return () => {
      el.removeEventListener('pointerdown', down)
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
      el.removeEventListener('wheel', wheel)
    }
  }, [])

  const refit = useCallback(() => {
    manual.current = false
    if (model && size.w > 1) setView(fitView(model, size.w, size.h))
  }, [model, size])

  return (
    <div className={s.wrap} data-testid="map2d" data-ready={ready ? '1' : undefined}>
      <div className={s.toolbar}>
        {model && model.floors.length > 1 && (
          <Segmented
            size="sm"
            aria-label="Floor"
            value={String(activeFloor)}
            onChange={(v) => setFloor(Number(v))}
            options={model.floors.map((f) => ({ value: String(f.level), label: `F${f.level}`, title: f.name }))}
          />
        )}
        <span className={s.hint}>Drag pan · Scroll zoom · Double-click fit</span>
        <IconButton size="sm" variant="default" label="Fit to view" icon={<Maximize />} onClick={refit} />
      </div>
      <div ref={root} className={s.root} onDoubleClick={refit}>
        <canvas ref={canvas} className={s.canvas} style={{ width: size.w, height: size.h }} />
      </div>
    </div>
  )
}
