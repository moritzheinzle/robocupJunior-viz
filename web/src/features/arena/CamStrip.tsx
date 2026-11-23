import { ScanSearch } from 'lucide-react'
import { IconButton } from '../../ds'
import { StreamCanvas } from '../stream/StreamCanvas'
import { asDetection, overlayBoxes } from './detection'
import { useArena } from './arenaStore'
import s from './Arena.module.css'

function DetectionOverlay({ meta, size }: { meta: unknown; size: { w: number; h: number } }) {
  const det = asDetection(meta)
  if (!det) return null
  return (
    <g>
      {overlayBoxes(det, size).map((b, i) => (
        <g key={i}>
          <rect className={s.detHalo} x={b.x} y={b.y} width={b.w} height={b.h} />
          <rect className={s.detBox} x={b.x} y={b.y} width={b.w} height={b.h} />
          {b.text && (
            <text className={s.detText} x={b.x + 3} y={b.labelY}>
              {b.text}
            </text>
          )}
        </g>
      ))}
    </g>
  )
}

/** The two fisheye cameras at 4:3, each with an optional detection overlay (boxes, label, confidence). */
export function CamStrip() {
  const overlay = useArena((a) => a.detections)
  const toggle = useArena((a) => a.toggleDetections)
  const cams = [
    { key: 'arena.cam.left', label: 'Left' },
    { key: 'arena.cam.right', label: 'Right' },
  ]
  return (
    <div className={s.strip} data-testid="cam-strip">
      {cams.map((c) => (
        <StreamCanvas
          key={c.key}
          streamKey={c.key}
          fit="contain"
          className={s.cam}
          overlay={overlay ? (meta, size) => <DetectionOverlay meta={meta} size={size} /> : undefined}
        >
          <span className={s.camLabel}>{c.label}</span>
          {c.key.endsWith('right') && (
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
          )}
        </StreamCanvas>
      ))}
    </div>
  )
}
