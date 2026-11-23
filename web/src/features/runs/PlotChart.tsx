import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useTheme } from '../../ds'
import { RUN_STYLES, type RunStyle } from './metrics'
import s from './Runs.module.css'

export interface PlotSeries {
  label: string
  style: RunStyle
  /** False draws the legend entry as unavailable (the run has no values). */
  has?: boolean
}

export interface PlotChartProps {
  title: string
  data: uPlot.AlignedData
  series: PlotSeries[]
  xLabel: string
  height?: number
  /** Shown right of the title, e.g. "downsampled 4200 to 500". */
  note?: ReactNode
  testId?: string
}

const MAX_MARKED = 40

const cssVar = (el: Element, name: string): string => getComputedStyle(el).getPropertyValue(name).trim()

function shape(ctx: CanvasRenderingContext2D, kind: RunStyle['marker'], x: number, y: number, r: number): void {
  ctx.beginPath()
  if (kind === 'circle') ctx.arc(x, y, r, 0, Math.PI * 2)
  else if (kind === 'square') ctx.rect(x - r, y - r, 2 * r, 2 * r)
  else if (kind === 'triangle') {
    ctx.moveTo(x, y - r * 1.2)
    ctx.lineTo(x + r * 1.1, y + r * 0.9)
    ctx.lineTo(x - r * 1.1, y + r * 0.9)
    ctx.closePath()
  } else {
    ctx.moveTo(x, y - r * 1.3)
    ctx.lineTo(x + r * 1.3, y)
    ctx.lineTo(x, y + r * 1.3)
    ctx.lineTo(x - r * 1.3, y)
    ctx.closePath()
  }
  ctx.fill()
  ctx.stroke()
}

/** One legend swatch: the line style and marker of a series, drawn the same way the plot draws it. */
export function Swatch({ style, dim }: { style: RunStyle; dim?: boolean }) {
  const stroke = `var(${style.tone})`
  const fill = style.hollow ? 'var(--bg)' : stroke
  return (
    <svg width="30" height="12" viewBox="0 0 30 12" aria-hidden className={s.swatch} style={{ opacity: dim ? 0.35 : 1 }}>
      <line x1="1" y1="6" x2="29" y2="6" stroke={stroke} strokeWidth={style.width} strokeDasharray={style.dash.join(' ') || undefined} />
      <g transform="translate(15 6)" stroke={stroke} strokeWidth="1.2" fill={fill}>
        {style.marker === 'circle' && <circle r="3" />}
        {style.marker === 'square' && <rect x="-3" y="-3" width="6" height="6" />}
        {style.marker === 'triangle' && <path d="M0 -3.6 L3.3 2.7 L-3.3 2.7 Z" />}
        {style.marker === 'diamond' && <path d="M0 -3.9 L3.9 0 L0 3.9 L-3.9 0 Z" />}
      </g>
    </svg>
  )
}

const fmt = (v: number | null | undefined): string => (v == null ? '–' : Math.abs(v) >= 1000 ? v.toFixed(0) : String(+v.toPrecision(4)))

/**
 * A uPlot line chart for runs. Series differ by tone, dash, width and marker only (see RUN_STYLES); `null` values are
 * gaps. Colours come from the CSS tokens at creation and on theme change; uPlot draws at the device pixel ratio, and the
 * plot is rebuilt when the ratio changes (moving the window to another screen).
 */
export function PlotChart({ title, data, series, xLabel, height = 190, note, testId }: PlotChartProps) {
  const host = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const theme = useTheme()
  const [dpr, setDpr] = useState(() => (typeof devicePixelRatio === 'number' ? devicePixelRatio : 1))
  const [cursor, setCursor] = useState<number | null>(null)
  const latest = useRef({ data, series })
  latest.current = { data, series }
  const n = data[0]?.length ?? 0

  useEffect(() => {
    const mq = matchMedia(`(resolution: ${dpr}dppx)`)
    const on = () => setDpr(devicePixelRatio)
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [dpr])

  const sig = series.map((x) => `${x.label}|${x.style.tone}|${x.style.dash}|${x.style.width}|${x.style.marker}`).join(';')
  useEffect(() => {
    const el = host.current
    if (!el) return
    const colors = { '--text': cssVar(el, '--text'), '--text-muted': cssVar(el, '--text-muted') }
    const bg = cssVar(el, '--bg')
    const faint = cssVar(el, '--text-faint')
    const grid = cssVar(el, '--border')
    const font = `${cssVar(el, '--text-xs') || '11px'} ${cssVar(el, '--font-sans') || 'sans-serif'}`
    const cur = latest.current
    const opts: uPlot.Options = {
      width: Math.max(160, el.clientWidth),
      height,
      pxAlign: true,
      padding: [8, 10, 0, 0],
      legend: { show: false },
      cursor: { points: { show: false }, drag: { x: false, y: false } },
      scales: { x: { time: false }, y: { range: (_u, min, max) => (min === max ? [min - 1, max + 1] : [min - (max - min) * 0.06, max + (max - min) * 0.06]) } },
      axes: [
        { stroke: faint, font, label: xLabel, labelFont: font, labelSize: 16, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1 }, values: (_u, v) => v.map((t) => String(+t.toPrecision(6))) },
        { stroke: faint, font, size: 48, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1 }, values: (_u, v) => v.map((t) => String(+t.toPrecision(3))) },
      ],
      series: [
        {},
        ...cur.series.map(
          (x): uPlot.Series => ({
            label: x.label,
            stroke: colors[x.style.tone],
            width: x.style.width,
            dash: x.style.dash.length ? x.style.dash : undefined,
            spanGaps: false,
            points: { show: false },
          }),
        ),
      ],
      hooks: {
        setCursor: [(u) => setCursor(u.cursor.idx ?? null)],
        draw: [
          (u) => {
            if (u.data[0].length > MAX_MARKED) return
            const ctx = u.ctx
            const px = devicePixelRatio || 1
            ctx.save()
            ctx.beginPath()
            ctx.rect(u.bbox.left, u.bbox.top, u.bbox.width, u.bbox.height)
            ctx.clip()
            latest.current.series.forEach((x, i) => {
              ctx.strokeStyle = colors[x.style.tone]
              ctx.fillStyle = x.style.hollow ? bg : colors[x.style.tone]
              ctx.lineWidth = 1.4 * px
              ctx.setLineDash([])
              const ys = u.data[i + 1]
              const every = Math.max(1, Math.ceil(ys.length / 10)) // about ten markers per series, staggered so series do not stack
              for (let j = 0; j < ys.length; j++) {
                const v = ys[j]
                if (v == null || (j + i) % every !== 0) continue
                shape(ctx, x.style.marker, u.valToPos(u.data[0][j], 'x', true), u.valToPos(v, 'y', true), 3.2 * px)
              }
            })
            ctx.restore()
          },
        ],
      },
    }
    const u = new uPlot(opts, cur.data, el)
    plot.current = u
    const ro = new ResizeObserver(() => {
      const w = Math.max(160, el.clientWidth)
      if (w !== u.width) u.setSize({ width: w, height })
    })
    ro.observe(el)
    return () => {
      ro.disconnect()
      u.destroy()
      plot.current = null
    }
  }, [theme, dpr, height, xLabel, sig]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    plot.current?.setData(data)
  }, [data])

  const at = cursor != null && cursor < n ? cursor : null
  return (
    <figure className={s.figure} data-testid={testId} data-points={n}>
      <figcaption className={s.figHead}>
        <span className={s.figTitle}>{title}</span>
        {note && <span className={s.figNote}>{note}</span>}
      </figcaption>
      <ul className={s.legend} aria-label={`${title} legend`}>
        {series.map((x, i) => (
          <li key={x.label + i} className={s.legendItem} data-has={x.has === false ? '0' : '1'}>
            <Swatch style={x.style} dim={x.has === false} />
            <span className={s.legendLabel}>{x.label}</span>
            <span className={s.legendValue}>{x.has === false ? 'no data' : fmt(at != null ? (data[i + 1]?.[at] as number | null) : null)}</span>
          </li>
        ))}
        {at != null && <li className={s.legendAt}>{xLabel} {fmt(data[0][at])}</li>}
      </ul>
      <div className={s.plotWrap}>
        <div ref={host} className={s.plot} role="img" aria-label={`${title} by ${xLabel}`} />
        {n === 0 && <div className={s.plotEmpty}>No points</div>}
      </div>
    </figure>
  )
}

export { RUN_STYLES }
