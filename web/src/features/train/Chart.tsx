import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { useEffect, useRef } from 'react'
import { useTheme } from '../../ds'
import s from './Chart.module.css'

export interface ChartSeries {
  label: string
  /** Line dash, e.g. [5, 4]. Series are told apart by tone (text vs muted), dash and width, never by hue. */
  dash?: number[]
  width?: number
  tone: 'strong' | 'muted'
}

export interface ChartProps {
  title: string
  data: uPlot.AlignedData
  series: ChartSeries[]
  /** Fixed y range (accuracy 0..1). */
  yRange?: [number, number]
  percent?: boolean
  height?: number
  /** Total x extent, so a half-finished run keeps its final scale. */
  xMax?: number
  testId?: string
}

const cssVar = (el: Element, name: string): string => getComputedStyle(el).getPropertyValue(name).trim()

/** Integer epochs on the x axis; sparse ticks. */
const epochIncrs = [1, 2, 5, 10, 20, 50, 100]

/** Point markers are drawn only up to this many epochs; a live run crosses it while the plot stays mounted. */
const MAX_MARKED_POINTS = 40

/**
 * A uPlot line chart in the design tokens. Colours are read from the CSS variables of the host element at creation
 * and on theme change, so light and dark follow tokens.css. uPlot draws with the device pixel ratio itself, which keeps
 * lines crisp on HiDPI screens; the size follows the container (ResizeObserver).
 */
export function Chart({ title, data, series, yRange, percent, height = 180, xMax, testId }: ChartProps) {
  const host = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const theme = useTheme()
  const latest = useRef({ data, xMax })
  latest.current = { data, xMax }

  useEffect(() => {
    const el = host.current
    if (!el) return
    const text = cssVar(el, '--text')
    const muted = cssVar(el, '--text-muted')
    const faint = cssVar(el, '--text-faint')
    const grid = cssVar(el, '--border')
    const font = `${cssVar(el, '--text-xs') || '11px'} ${cssVar(el, '--font-sans') || 'sans-serif'}`
    const fmt = (v: number | null | undefined) => (v == null ? '–' : percent ? `${(v * 100).toFixed(1)}%` : Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3))
    const opts: uPlot.Options = {
      width: Math.max(160, el.clientWidth),
      height,
      padding: [8, 8, 0, 0],
      cursor: { points: { size: 7, stroke: text, fill: cssVar(el, '--bg'), width: 1.5 }, drag: { x: false, y: false } },
      legend: { live: true },
      scales: {
        x: { time: false, range: (_u, min, max) => [Math.min(min, 1), Math.max(max, latest.current.xMax || 0, 2)] },
        y: yRange ? { range: () => yRange } : { range: (_u, min, max) => [min < 0 ? min * 1.1 : min * 0.9, max > 0 ? max * 1.05 : max * 0.95 || 1] }, // fitness can be negative
      },
      axes: [
        { stroke: faint, font, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1 }, incrs: epochIncrs, values: (_u, vals) => vals.map((v) => String(v)) },
        { stroke: faint, font, size: 44, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid, width: 1 }, values: (_u, vals) => vals.map((v) => (percent ? `${Math.round(v * 100)}%` : String(+v.toPrecision(3)))) },
      ],
      series: [
        { label: 'epoch', value: (_u, v) => (v == null ? '–' : String(v)) },
        ...series.map(
          (x): uPlot.Series => ({
            label: x.label,
            stroke: x.tone === 'strong' ? text : muted,
            width: x.width ?? 1.5,
            dash: x.dash,
            spanGaps: true,
            value: (_u, v) => fmt(v),
            points: { show: (u) => u.data[0].length <= MAX_MARKED_POINTS, size: 5, stroke: x.tone === 'strong' ? text : muted, fill: cssVar(el, '--bg'), width: 1.5 },
          }),
        ),
      ],
    }
    const u = new uPlot(opts, latest.current.data, el)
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
    // series/yRange/percent are static per chart; theme and height recreate the plot
  }, [theme, height]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    plot.current?.setData(data)
  }, [data, xMax])

  return (
    <figure className={s.figure} data-testid={testId} data-points={data[0]?.length ?? 0}>
      <figcaption className={s.title}>{title}</figcaption>
      <div ref={host} className={s.host} role="img" aria-label={`${title} by epoch`} />
    </figure>
  )
}
