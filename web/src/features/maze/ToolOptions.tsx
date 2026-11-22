import { mazeTiles, cognitiveRings } from '../../ds/data-colors'
import { Segmented, Tooltip, KeyHint, cx } from '../../ds'
import { useMaze, type FeatureKind, type PaintSurface, type Tool } from './store'
import { MAX_RINGS, RING_NAMES, RING_VALUES, VICTIM_KINDS, ringState, ringSum, type RingValue, type VictimKind } from './victims'
import s from './ToolOptions.module.css'

export const SURFACES: { value: PaintSurface; label: string; hint: string }[] = [
  { value: 'standard', label: 'White', hint: 'Normal tile' },
  { value: 'silver', label: 'Silver', hint: 'Checkpoint' },
  { value: 'blue', label: 'Blue', hint: 'Swamp: 5 s stop' },
  { value: 'black', label: 'Black', hint: 'Hole / trap' },
  { value: 'red', label: 'Red', hint: 'Hazard' },
]

const FEATURES: { value: FeatureKind; label: string; title: string }[] = [
  { value: 'cylinder', label: 'Cylinder', title: 'Cylinder obstacle: click to place, click it again to remove' },
  { value: 'box', label: 'Box', title: 'Box obstacle: click to place, click it again to remove' },
  { value: 'bump', label: 'Bump', title: 'Speed bump: click cycles E-W, N-S, none' },
  { value: 'debris', label: 'Debris', title: 'Debris tile: click or drag' },
  { value: 'hazard', label: 'Hazard', title: 'Hazard zone: click or drag' },
]

const HINTS: Record<Tool, string> = {
  select: 'Click a tile or drag a box to select. Pick a surface in the inspector to paint the selection. Del clears it.',
  wall: 'Click a tile edge to toggle a wall, drag along edges to draw or erase a run. Right-click removes.',
  paint: 'Click or drag to paint. Shift-drag fills a rectangle, Alt-click picks a surface, right-click paints white.',
  victim: 'Click a wall to place a victim, drag to slide or move it. Right-click or Del removes.',
  start: 'Click a tile to set the start. Clicking the start again turns the robot by 90 degrees.',
  checkpoint: 'Click or drag to toggle silver checkpoint tiles.',
  ramp: 'Click the side of a tile the ramp rises towards. Right-click turns it back into a floor tile.',
  feature: 'Place obstacles, bumps, debris and hazard zones on tiles.',
  erase: 'Click or drag to remove tiles (leaves a void, e.g. on upper floors).',
}

export function SurfaceSwatch({ value, active, onClick, compact }: { value: PaintSurface; active: boolean; onClick: () => void; compact?: boolean }) {
  const info = SURFACES.find((x) => x.value === value)!
  const i = SURFACES.indexOf(info)
  return (
    <Tooltip
      content={
        <>
          {info.label}: {info.hint}
          <KeyHint keys={['Alt', String(i + 1)]} inverted />
        </>
      }
    >
      <button
        type="button"
        className={cx(s.swatch, active && s.on, compact && s.compact)}
        aria-label={`${info.label} tile`}
        aria-pressed={active}
        data-testid={`surface-${value}`}
        onClick={onClick}
      >
        <span className={s.chip} style={{ background: mazeTiles[value] }} />
        {!compact && info.label}
      </button>
    </Tooltip>
  )
}

export function RingEditor() {
  const rings = useMaze((m) => m.rings)
  const count = useMaze((m) => m.ringCount)
  const setRings = useMaze((m) => m.setRings)
  const setCount = useMaze((m) => m.setRingCount)
  const used = rings.slice(0, count)
  const sum = ringSum(used)
  const state = ringState(sum)
  const cycle = (i: number, dir: 1 | -1) => {
    const idx = RING_VALUES.indexOf(rings[i])
    const next = RING_VALUES[(idx + dir + RING_VALUES.length) % RING_VALUES.length] as RingValue
    setRings(rings.map((r, k) => (k === i ? next : r)))
  }
  return (
    <div className={s.rings} data-testid="ring-editor">
      <span className={s.label}>Rings</span>
      <div className={s.ringRow} role="group" aria-label="Ring values, outer to inner">
        {used.map((v, i) => (
          <button
            key={i}
            type="button"
            className={s.ring}
            style={{ background: cognitiveRings[String(v) as keyof typeof cognitiveRings] }}
            aria-label={`Ring ${i + 1}: ${RING_NAMES[v]} ${v > 0 ? '+' : ''}${v}. Click to change`}
            title={`Ring ${i + 1}: ${RING_NAMES[v]} (${v > 0 ? '+' : ''}${v}). Click next, right-click previous`}
            onClick={() => cycle(i, 1)}
            onContextMenu={(e) => {
              e.preventDefault()
              cycle(i, -1)
            }}
          >
            {v > 0 ? `+${v}` : v}
          </button>
        ))}
      </div>
      <Segmented
        size="sm"
        aria-label="Ring count"
        value={String(count)}
        onChange={(v) => setCount(Number(v))}
        options={Array.from({ length: MAX_RINGS }, (_, i) => ({ value: String(i + 1), label: String(i + 1), title: `${i + 1} rings` }))}
      />
      <span className={cx(s.sum, 'tnum')} data-testid="ring-sum">
        Sum {sum > 0 ? `+${sum}` : sum} = {state === 'fake' ? 'decoy' : state}
        {count !== MAX_RINGS && <span className={s.warn}> (rules: {MAX_RINGS} rings)</span>}
      </span>
    </div>
  )
}

/** Options of the active tool, shown in a slim bar above the canvas. */
export function ToolOptions() {
  const tool = useMaze((m) => m.tool)
  const surface = useMaze((m) => m.surface)
  const setSurface = useMaze((m) => m.setSurface)
  const kind = useMaze((m) => m.victimKind)
  const setKind = useMaze((m) => m.setVictimKind)
  const feature = useMaze((m) => m.feature)
  const setFeature = useMaze((m) => m.setFeature)
  return (
    <div className={s.bar} data-testid="tool-options">
      {tool === 'paint' && (
        <div className={s.group} role="group" aria-label="Surface">
          {SURFACES.map((x) => (
            <SurfaceSwatch key={x.value} value={x.value} active={surface === x.value} onClick={() => setSurface(x.value)} />
          ))}
        </div>
      )}
      {tool === 'victim' && (
        <>
          <Segmented<VictimKind>
            size="sm"
            aria-label="Victim type"
            value={kind}
            onChange={setKind}
            options={VICTIM_KINDS.map((k) => ({ value: k.value, label: k.label, title: `${k.label} victim` }))}
          />
          {kind === 'cognitive' && <RingEditor />}
        </>
      )}
      {tool === 'feature' && (
        <Segmented<FeatureKind> size="sm" aria-label="Feature" value={feature} onChange={setFeature} options={FEATURES.map((f) => ({ value: f.value, label: f.label, title: f.title }))} />
      )}
      <span className={s.hint}>{HINTS[tool]}</span>
    </div>
  )
}
