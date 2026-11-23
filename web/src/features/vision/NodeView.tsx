import { Handle, Position, type NodeProps } from '@xyflow/react'
import { Eye } from 'lucide-react'
import { memo } from 'react'
import { cx } from '../../ds'
import { useEditor } from './api'
import { useVisionMeta } from './meta'
import { handleId, pinShape, type FlowNodeData, type GPin } from './model'
import s from './Vision.module.css'

function Pin({ pin, side }: { pin: GPin; side: 'in' | 'out' }) {
  return (
    <div className={cx(s.pin, side === 'out' && s.pinOut)} title={`${pin.name} (${pin.pin_type})`}>
      <Handle
        id={handleId(side, pin.id)}
        type={side === 'in' ? 'target' : 'source'}
        position={side === 'in' ? Position.Left : Position.Right}
        className={s.handle}
        data-shape={pinShape(pin.pin_type)}
        data-pin-type={pin.pin_type}
      />
      <span className={s.pinName}>{pin.name}</span>
    </div>
  )
}

function Timing({ id }: { id: number }) {
  const ms = useVisionMeta((m) => m.ms[id])
  const info = useVisionMeta((m) => m.info[id])
  if (ms == null && !info) return null
  return (
    <>
      {info && (
        <span className={s.tag} title={info}>
          {info}
        </span>
      )}
      {ms != null && (
        <span className={cx(s.nodeMs, 'tnum')} title="Evaluation time of this node">
          {ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms
        </span>
      )}
    </>
  )
}

/** One graph node: title, inspect toggle, timing, then input pins on the left and output pins on the right. */
export const NodeView = memo(function NodeView({ data, selected }: NodeProps) {
  const gn = (data as FlowNodeData).gn
  const inspected = useEditor((e) => e.inspect === gn.id)
  const rows = Math.max(gn.inputs.length, gn.outputs.length)
  return (
    <div className={cx(s.node, selected && s.nodeSelected, gn.bypass && s.nodeBypass, inspected && s.nodeInspected)} data-testid={`node-${gn.id}`} data-op={gn.op}>
      <div className={s.nodeHead}>
        <span className={s.nodeTitle}>{gn.title ?? gn.op}</span>
        {gn.bypass && <span className={s.tag}>bypass</span>}
        <Timing id={gn.id} />
        <button
          type="button"
          className={cx(s.inspectBtn, 'nodrag', inspected && s.inspectOn)}
          aria-label={inspected ? 'Stop inspecting this node' : 'Inspect this node'}
          aria-pressed={inspected}
          title={inspected ? 'Inspecting: the output preview shows this node' : 'Show this node in the output preview'}
          onClick={(e) => {
            e.stopPropagation()
            useEditor.getState().setInspect(inspected ? null : gn.id)
          }}
        >
          <Eye size={12} />
        </button>
      </div>
      <div className={s.pins}>
        {Array.from({ length: rows }, (_, i) => (
          <div className={s.pinRow} key={i}>
            {gn.inputs[i] ? <Pin pin={gn.inputs[i]} side="in" /> : <span />}
            {gn.outputs[i] ? <Pin pin={gn.outputs[i]} side="out" /> : <span />}
          </div>
        ))}
      </div>
    </div>
  )
})
