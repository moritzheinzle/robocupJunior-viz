import { Layers, ScanSearch } from 'lucide-react'
import { useState } from 'react'
import { api } from '../../api/client'
import { IconButton, useTheme, victimTypes } from '../../ds'
import { StreamCanvas } from '../stream/StreamCanvas'
import { asDetection, overlayBoxes, type DetectionMeta } from './detection'
import { useArena } from './arenaStore'
import s from './Arena.module.css'

function boxColor(label: string, conf: number, theme: 'light' | 'dark'): string {
  const pal = victimTypes[theme]
  if (!label || conf < 0.5) return pal.neutral
  const k = label.toLowerCase()
  if (k.includes('happy') || k.includes('harmed') || k.includes('green')) return pal.happy
  if (k.includes('sad') || k.includes('unharmed') || k.includes('blue')) return pal.sad
  if (k.includes('fake') || k.includes('neg')) return pal.fake
  if (k.includes('cog') || k.includes('red') || k.includes('yellow')) return pal.cognitive
  return pal.happy
}

function cornerPath(x: number, y: number, w: number, h: number): string {
  const c = Math.max(6, Math.min(14, Math.min(w, h) * 0.28))
  return [
    `M ${x} ${y + c} L ${x} ${y} L ${x + c} ${y}`,
    `M ${x + w - c} ${y} L ${x + w} ${y} L ${x + w} ${y + c}`,
    `M ${x} ${y + h - c} L ${x} ${y + h} L ${x + c} ${y + h}`,
    `M ${x + w - c} ${y + h} L ${x + w} ${y + h} L ${x + w} ${y + h - c}`,
  ].join(' ')
}

function DetectionOverlay({ meta, size }: { meta: unknown; size: { w: number; h: number } }) {
  const theme = useTheme()
  const det = asDetection(meta)
  if (!det) return null
  return (
    <g>
      {overlayBoxes(det, size).map((b, i) => {
        const col = boxColor(b.label, b.conf, theme)
        const pillW = Math.max(32, b.text.length * 7.8 + 12)
        const pillY = b.labelY - 13
        return (
          <g key={i}>
            <rect className={s.detHalo} x={b.x} y={b.y} width={b.w} height={b.h} rx={3} />
            <rect className={s.detBox} x={b.x} y={b.y} width={b.w} height={b.h} rx={3} style={{ stroke: col, fill: col }} />
            <path className={s.detCorner} d={cornerPath(b.x, b.y, b.w, b.h)} style={{ stroke: col }} />
            {b.text && (
              <>
                <rect className={s.detPill} x={b.x} y={pillY} width={pillW} height={18} rx={4} style={{ stroke: col }} />
                <text className={s.detText} x={b.x + 6} y={b.labelY} style={{ fill: col }}>
                  {b.text}
                </text>
              </>
            )}
          </g>
        )
      })}
    </g>
  )
}

/** The two fisheye cameras at 4:3, with pipeline output toggle, final result pill, and optional ROI overlay. */
export function CamStrip() {
  const overlay = useArena((a) => a.detections)
  const toggle = useArena((a) => a.toggleDetections)
  const [pipelineView, setPipelineView] = useState(false)
  const [results, setResults] = useState<Record<string, DetectionMeta | null>>({})

  const togglePipeline = async () => {
    const next = !pipelineView
    setPipelineView(next)
    await api.POST('/api/arena/cam-pipeline', { body: { on: next } })
  }

  const cams = [
    { key: 'arena.cam.left', label: 'Left' },
    { key: 'arena.cam.right', label: 'Right' },
  ]
  return (
    <div className={s.strip} data-testid="cam-strip">
      {cams.map((c) => {
        const det = results[c.key]
        const summary = det?.label
          ? `${det.label} ${Math.round(det.conf * 100)}% · ${det.ms} ms`
          : det
            ? `idle · ${det.ms} ms`
            : null
        return (
          <StreamCanvas
            key={c.key}
            streamKey={c.key}
            fit="contain"
            className={s.cam}
            onFrame={(f) => {
              const d = asDetection(f.meta)
              if (d) setResults((p) => (p[c.key]?.seq === d.seq ? p : { ...p, [c.key]: d }))
            }}
            overlay={overlay && !pipelineView ? (meta, size) => <DetectionOverlay meta={meta} size={size} /> : undefined}
          >
            <span className={s.camLabel}>
              {c.label}
              {pipelineView ? ' (Pipeline)' : ''}
            </span>
            {summary && <span className={s.camResult}>{summary}</span>}
            {c.key.endsWith('right') && (
              <>
                <IconButton
                  className={s.pipeToggle}
                  size="sm"
                  variant="default"
                  label={pipelineView ? 'Show raw fisheye' : 'Show pipeline result'}
                  icon={<Layers />}
                  active={pipelineView}
                  onClick={() => void togglePipeline()}
                  data-testid="cam-pipeline-toggle"
                />
                <IconButton
                  className={s.detToggle}
                  size="sm"
                  variant="default"
                  label={overlay ? 'Hide detections' : 'Show detections'}
                  icon={<ScanSearch />}
                  active={overlay}
                  onClick={toggle}
                  data-testid="det-toggle"
                />
              </>
            )}
          </StreamCanvas>
        )
      })}
    </div>
  )
}
