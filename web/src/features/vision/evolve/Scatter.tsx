import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { memo, useEffect, useRef, useState } from 'react'
import { useTheme } from '../../../ds'
import { formatMs, type Point } from './model'
import s from './Evolve.module.css'

interface Props {
  points: readonly Point[]
  selectedId: number | null
  /** Champion id (the highlighted ring when nothing is pinned). */
  onSelect: (id: number) => void
  height?: number
}

const cssVar = (el: Element, name: string): string => getComputedStyle(el).getPropertyValue(name).trim()
const HIT = 12

interface Colors {
  text: string
  muted: string
  faint: string
  grid: string
  bg: string
}

/**
 * Quality (y) against latency (x) of the current candidates. Series are told apart by marker shape, fill and gray level,
 * never by hue: population = small open circle, Pareto front = filled square on a thin front line, champion = filled
 * diamond, selected = ring. The markers are drawn on uPlot's canvas in device pixels, so they stay sharp at any DPR.
 */
export const Scatter = memo(function Scatter({ points, selectedId, onSelect, height = 200 }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const theme = useTheme()
  const live = useRef({ points, selectedId, onSelect })
  live.current = { points, selectedId, onSelect }
  const [hover, setHover] = useState<Point | null>(null)

  useEffect(() => {
    const el = host.current
    if (!el) return
    const c: Colors = { text: cssVar(el, '--text'), muted: cssVar(el, '--text-muted'), faint: cssVar(el, '--text-faint'), grid: cssVar(el, '--border'), bg: cssVar(el, '--bg') }
    const font = `${cssVar(el, '--text-xs') || '11px'} ${cssVar(el, '--font-sans') || 'sans-serif'}`

    const nearest = (u: uPlot, left: number, top: number): Point | null => {
      let best: Point | null = null
      let bd = HIT * HIT
      for (const p of live.current.points) {
        const dx = u.valToPos(p.x, 'x') - left
        const dy = u.valToPos(p.y, 'y') - top
        const d = dx * dx + dy * dy
        if (d <= bd) {
          bd = d
          best = p
        }
      }
      return best
    }

    const draw = (u: uPlot) => {
      const { ctx } = u
      const k = uPlot.pxRatio
      const pos = (p: Point): [number, number] => [u.valToPos(p.x, 'x', true), u.valToPos(p.y, 'y', true)]
      const pts = live.current.points
      ctx.save()
      ctx.beginPath()
      ctx.rect(u.bbox.left, u.bbox.top, u.bbox.width, u.bbox.height)
      ctx.clip()
      // Pareto front line
      const front = pts.filter((p) => p.kind !== 'population').sort((a, b) => a.x - b.x)
      if (front.length > 1) {
        ctx.beginPath()
        front.forEach((p, i) => {
          const [x, y] = pos(p)
          if (i) ctx.lineTo(x, y)
          else ctx.moveTo(x, y)
        })
        ctx.strokeStyle = c.faint
        ctx.lineWidth = 1 * k
        ctx.setLineDash([3 * k, 3 * k])
        ctx.stroke()
        ctx.setLineDash([])
      }
      for (const p of pts) {
        if (p.kind !== 'population') continue
        const [x, y] = pos(p)
        ctx.beginPath()
        ctx.arc(x, y, 3 * k, 0, 2 * Math.PI)
        ctx.strokeStyle = c.muted
        ctx.lineWidth = 1.25 * k
        ctx.stroke()
      }
      for (const p of pts) {
        if (p.kind !== 'pareto') continue
        const [x, y] = pos(p)
        const r = 3.5 * k
        ctx.fillStyle = c.muted
        ctx.fillRect(x - r, y - r, 2 * r, 2 * r)
      }
      for (const p of pts) {
        if (p.kind !== 'champion') continue
        const [x, y] = pos(p)
        const r = 6 * k
        ctx.beginPath()
        ctx.moveTo(x, y - r)
        ctx.lineTo(x + r, y)
        ctx.lineTo(x, y + r)
        ctx.lineTo(x - r, y)
        ctx.closePath()
        ctx.fillStyle = c.text
        ctx.fill()
        ctx.strokeStyle = c.bg
        ctx.lineWidth = 1.25 * k
        ctx.stroke()
      }
      const sel = live.current.selectedId
      const chosen = sel == null ? pts.find((p) => p.kind === 'champion') : pts.find((p) => p.id === sel)
      if (chosen) {
        const [x, y] = pos(chosen)
        ctx.beginPath()
        ctx.arc(x, y, 10 * k, 0, 2 * Math.PI)
        ctx.strokeStyle = c.text
        ctx.lineWidth = 1.5 * k
        ctx.stroke()
      }
      ctx.restore()
    }

    const axis = { stroke: c.faint, font, grid: { stroke: c.grid, width: 1 }, ticks: { stroke: c.grid, width: 1 } }
    const u = new uPlot(
      {
        width: Math.max(160, el.clientWidth),
        height,
        padding: [8, 12, 0, 0],
        legend: { show: false },
        cursor: { drag: { x: false, y: false }, points: { show: false } },
        scales: {
          x: {
            time: false,
            range: () => {
              const xs = live.current.points.map((p) => p.x)
              const hi = xs.length ? Math.max(...xs) : 1
              return [0, Math.max(hi * 1.1, 0.5)]
            },
          },
          y: {
            range: () => {
              const ys = live.current.points.map((p) => p.y)
              if (!ys.length) return [0, 1]
              const lo = Math.min(...ys)
              const hi = Math.max(...ys)
              const pad = Math.max(0.02, (hi - lo) * 0.15)
              return [Math.max(0, lo - pad), Math.min(1.05, hi + pad)]
            },
          },
        },
        axes: [
          { ...axis, values: (_u, v) => v.map((n) => `${+n.toPrecision(3)}`), label: 'ms', labelFont: font, labelSize: 14, labelGap: 0 },
          { ...axis, size: 40, values: (_u, v) => v.map((n) => n.toFixed(2)) },
        ],
        series: [{}, { paths: () => null, points: { show: false } }],
        hooks: {
          draw: [draw],
          setCursor: [
            (uu) => {
              const { left, top } = uu.cursor
              setHover(left == null || top == null || left < 0 ? null : nearest(uu, left, top))
            },
          ],
        },
      },
      [[0], [0]],
      el,
    )
    plot.current = u
    const over = u.over
    const onClick = () => {
      const { left, top } = u.cursor
      if (left == null || top == null || left < 0) return
      const p = nearest(u, left, top)
      if (p) live.current.onSelect(p.id)
    }
    over.addEventListener('click', onClick)
    over.style.cursor = 'crosshair'
    const ro = new ResizeObserver(() => {
      const w = Math.max(160, el.clientWidth)
      if (w !== u.width) u.setSize({ width: w, height })
    })
    ro.observe(el)
    return () => {
      ro.disconnect()
      over.removeEventListener('click', onClick)
      u.destroy()
      plot.current = null
    }
  }, [theme, height])

  useEffect(() => {
    const xs = [...points].sort((a, b) => a.x - b.x)
    plot.current?.setData([xs.map((p) => p.x), xs.map((p) => p.y)])
  }, [points])

  useEffect(() => {
    plot.current?.redraw(false)
  }, [selectedId])

  return (
    <figure className={s.figure} data-testid="evolve-scatter" data-points={points.length}>
      <figcaption className={s.figTitle}>
        <span>Quality vs latency</span>
        <span className={s.legend} aria-hidden>
          <span>○ population</span>
          <span>■ Pareto</span>
          <span>◆ champion</span>
        </span>
      </figcaption>
      <div ref={host} className={s.plotHost} role="img" aria-label="Scatter plot of candidate quality against latency" />
      <div className={s.hoverRead} data-testid="evolve-scatter-hover">
        {hover ? (
          <span className="tnum">
            #{hover.id} {hover.kind}, quality {hover.y.toFixed(3)}, {formatMs(hover.x)} ms, {hover.nodes} nodes, gen {hover.generation}
          </span>
        ) : (
          <span className={s.note}>Hover a marker for its numbers, click to select it.</span>
        )}
      </div>
    </figure>
  )
})
