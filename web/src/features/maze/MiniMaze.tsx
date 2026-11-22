import { useEffect, useMemo, useRef, useState } from 'react'
import { useTheme } from '../../ds'
import { fitView, readMapPalette } from '../arena/map/draw'
import { drawEditor } from './draw'
import { levelList } from './edit'
import { docToMapModel } from './mapModel'
import type { MazeDoc } from './types'
import s from './MiniMaze.module.css'

/** Read-only, auto-fitted preview of a maze document (generator preview, open-maze popover). */
export function MiniMaze({ doc, level = 0, label = 'Maze preview' }: { doc: MazeDoc; level?: number; label?: string }) {
  const root = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0, dpr: 1 })
  const theme = useTheme()
  const lv = levelList(doc).includes(level) ? level : 0
  const model = useMemo(() => docToMapModel(doc, lv), [doc, lv])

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

  useEffect(() => {
    const cv = canvas.current
    if (!cv || size.w < 2) return
    cv.width = Math.round(size.w * size.dpr)
    cv.height = Math.round(size.h * size.dpr)
    const ctx = cv.getContext('2d')!
    ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0)
    drawEditor(ctx, doc, model, fitView(doc, size.w, size.h, 12), size, {
      theme, palette: readMapPalette(root.current!), level: lv, tool: 'select', hover: null, selection: [], selectedVictim: null,
      marquee: null, markers: new Map(), issueEdges: [], pulse: null, now: 0, ghost: null, dragVictim: null,
    })
    cv.dataset.painted = '1'
  }, [doc, model, size, theme, lv])

  return (
    <div ref={root} className={s.root} role="img" aria-label={label} data-testid="mini-maze">
      <canvas ref={canvas} className={s.canvas} style={{ width: size.w, height: size.h }} />
    </div>
  )
}
