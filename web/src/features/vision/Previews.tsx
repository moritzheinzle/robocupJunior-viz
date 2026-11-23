import { useState } from 'react'
import { Button, Segmented } from '../../ds'
import { StreamCanvas } from '../stream/StreamCanvas'
import { useEditor, useSources } from './api'
import { useCanvasUi } from './canvasUi'
import { asVisionMeta, pushMeta, roiBoxes, useVisionMeta } from './meta'
import s from './Vision.module.css'

type Which = 'out' | 'both'

function RoiOverlay({ meta, size }: { meta: unknown; size: { w: number; h: number } }) {
  const m = asVisionMeta(meta)
  if (!m) return null
  return (
    <g>
      {roiBoxes(m, size).map((b, i) => (
        <g key={i}>
          <rect className={s.roiHalo} x={b.x} y={b.y} width={b.w} height={b.h} />
          <rect className={s.roiBox} x={b.x} y={b.y} width={b.w} height={b.h} />
          {b.text && (
            <text className={s.roiText} x={b.x + 3} y={b.labelY}>
              {b.text}
            </text>
          )}
        </g>
      ))}
    </g>
  )
}

function Stats() {
  const meta = useVisionMeta((m) => m.meta)
  if (!meta) return <div className={s.stats} />
  return (
    <div className={s.stats} data-testid="vision-stats">
      <span className="tnum">{meta.total_ms.toFixed(1)} ms</span>
      <span className="tnum">
        {meta.boxes.length} ROI{meta.boxes.length === 1 ? '' : 's'}
      </span>
      {meta.detection && (
        <span className="tnum">
          {meta.detection.label} {Math.round(meta.detection.conf * 100)}%
        </span>
      )}
      {meta.inspected && <span>inspected node</span>}
    </div>
  )
}

const DUAL = new Set(['sim.dual', 'external.dual'])

/** Not-live sources must not look live: the last picture is veiled and says why. */
function SourceVeil({ state, reason }: { state: string; reason: string }) {
  if (state === 'live') return null
  return (
    <div className={s.sourceVeil} data-testid="vision-source-veil" data-state={state}>
      <strong>{state === 'stale' ? 'Stale' : 'No frame'}</strong>
      {reason && <span>{reason}</span>}
    </div>
  )
}

/** Source picture and pipeline output (or the inspected node) of the open tab, with ROI boxes drawn client side. */
export function Previews() {
  const tab = useEditor((e) => e.tab)
  const inspect = useEditor((e) => e.inspect)
  const graph = useEditor((e) => e.graph)
  const autoInspect = useCanvasUi((c) => c.autoInspect)
  const [which, setWhich] = useState<Which>('out')
  const { data: sources = [] } = useSources()
  if (!tab) return null
  const inspectedNode = inspect != null ? graph.nodes.find((n) => n.id === inspect) : undefined
  const info = sources.find((x) => x.key === tab.source.kind)
  const state = info?.state ?? (tab.sourceStatus ? 'unavailable' : 'live')
  const reason = info ? [info.reason, info.next_step].filter(Boolean).join(' ') : tab.sourceStatus
  const dual = DUAL.has(tab.source.kind) ? ' (left | right)' : ''
  const outLabel = inspectedNode ? `Substep: ${inspectedNode.title ?? inspectedNode.op}` : `Output${dual}`
  const out = (
    <StreamCanvas key={tab.streamOut} streamKey={tab.streamOut} className={s.preview} fit="contain" overlay={(m, size) => <RoiOverlay meta={m} size={size} />} onFrame={(f) => pushMeta(f.meta)}>
      <span className={s.previewLabel}>{outLabel}</span>
      <SourceVeil state={state} reason={reason} />
    </StreamCanvas>
  )
  const src = (
    <StreamCanvas key={tab.streamSrc} streamKey={tab.streamSrc} className={s.preview} fit="contain">
      <span className={s.previewLabel}>Source{dual}</span>
      <SourceVeil state={state} reason={reason} />
    </StreamCanvas>
  )
  return (
    <div className={s.previews} data-testid="vision-previews">
      <div className={s.previewHead}>
        <Segmented<Which>
          size="sm"
          aria-label="Preview"
          value={which}
          onChange={setWhich}
          options={[
            { value: 'out', label: 'Output' },
            { value: 'both', label: 'Both' },
          ]}
        />
        <Button
          size="sm"
          variant={autoInspect ? 'primary' : 'ghost'}
          onClick={() => useCanvasUi.getState().setAutoInspect(!autoInspect)}
          title="Automatically preview the clicked node's substep output"
        >
          Click = Preview
        </Button>
        {inspect != null && (
          <Button size="sm" variant="ghost" onClick={() => useEditor.getState().setInspect(null)}>
            Final output
          </Button>
        )}
        {state === 'live' ? <Stats /> : <div className={s.stats} />}
      </div>
      <div className={which === 'both' ? s.previewBoth : s.previewOne}>
        {out}
        {which === 'both' && src}
      </div>
      {state !== 'live' && (
        <p className={s.note} data-testid="vision-source-status" data-state={state}>
          Source {state}: {reason}
        </p>
      )}
    </div>
  )
}
