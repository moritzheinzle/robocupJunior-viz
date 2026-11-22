import { Camera, ChevronDown, Repeat } from 'lucide-react'
import { useCallback, useRef, useState } from 'react'
import { Button, Dialog, Menu, NumberField, Tooltip, KeyHint, cx, useTheme, victimTypes } from '../../ds'
import { victimColorKey } from '../maze/victims'
import { StreamCanvas } from '../stream/StreamCanvas'
import type { DrawnFrame } from '../../ws/streams'
import { capture, useData } from './store'
import { asCaptureMeta, type CaptureEntry, type CaptureMeta } from './model'
import { StudioInspector } from './StudioInspector'
import s from './Data.module.css'

const THUMB = { w: 128, h: 96 }

/** Label colour key (domain colours): smileys by mood, rings as cognitive, `fake_*` as decoys. */
const labelKey = (m: Pick<CaptureMeta, 'label' | 'victim_type'>) => victimColorKey({ category: m.victim_type === 'smiley' ? 'smiley' : 'cognitive', subtype: m.label })

function Overlay({ meta }: { meta: unknown }) {
  const m = asCaptureMeta(meta)
  if (!m?.bbox) return null
  const [x0, y0, x1, y1] = m.bbox
  const text = `${m.label}`
  return (
    <g data-testid="studio-overlay" data-label={m.label}>
      <rect className={s.bboxHalo} x={x0} y={y0} width={x1 - x0} height={y1 - y0} />
      <rect className={s.bbox} x={x0} y={y0} width={x1 - x0} height={y1 - y0} />
      <text className={s.bboxText} x={x0 + 3} y={y0 < 18 ? y1 + 15 : y0 - 6}>
        {text}
      </text>
    </g>
  )
}

function Chips({ meta }: { meta: CaptureMeta }) {
  const theme = useTheme()
  const color = victimTypes[theme][labelKey(meta)]
  return (
    <div className={s.chips} data-testid="studio-chips">
      <span className={s.chip}>
        <i className={s.dot} style={{ background: color }} />
        {meta.label}
      </span>
      <span className={s.chip}>
        <span className={s.chipK}>dist</span> {meta.pose.dist_cm.toFixed(1)} cm
      </span>
      <span className={s.chip}>
        <span className={s.chipK}>yaw</span> {meta.pose.yaw_deg.toFixed(0)}°
      </span>
      <span className={s.chip}>
        <span className={s.chipK}>exp</span> {meta.lighting.exposure.toFixed(2)}
      </span>
      <span className={s.chip}>
        <span className={s.chipK}>{Math.round(meta.lighting.kelvin)} K</span>
      </span>
      <span className={s.chip}>
        <span className={s.chipK}>grain</span> {meta.noise.grain.toFixed(1)}
      </span>
      <span className={s.chip}>
        <span className={s.chipK}>seed</span> {meta.seed}
      </span>
      {meta.ms != null && <span className={s.chip}>{Math.round(meta.ms)} ms</span>}
    </div>
  )
}

function Filmstrip({ onRepeat }: { onRepeat: (seed: number) => void }) {
  const history = useData((d) => d.history)
  const theme = useTheme()
  if (history.length === 0) return <div className={s.filmEmpty}>Captures appear here. Click one to repeat its seed.</div>
  return (
    <ul className={s.film} data-testid="studio-history" aria-label="Capture history">
      {history.map((h, i) => (
        <li key={h.seq}>
          <Tooltip content={`${h.meta.label}, seed ${h.meta.seed}. Click to repeat.`}>
            <button type="button" className={cx(s.thumb, i === 0 && s.thumbCurrent)} onClick={() => onRepeat(h.meta.seed)} aria-label={`Repeat capture ${h.meta.label} seed ${h.meta.seed}`}>
              {h.thumb ? <img src={h.thumb} alt="" width={THUMB.w} height={THUMB.h} /> : <span className={s.thumbPh} />}
              <span className={s.thumbLabel}>
                <i className={s.dot} style={{ background: victimTypes[theme][labelKey(h.meta)] }} />
                {h.meta.label}
              </span>
            </button>
          </Tooltip>
        </li>
      ))}
    </ul>
  )
}

function SeedDialog({ open, onOpenChange, initial }: { open: boolean; onOpenChange: (o: boolean) => void; initial: number }) {
  const [seed, setSeed] = useState(initial)
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Capture with seed"
      description="The same seed and settings give the same capture."
      width={360}
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>Cancel</Button>
          <Button
            variant="primary"
            data-testid="seed-capture"
            onClick={() => {
              onOpenChange(false)
              void capture(seed)
            }}
          >
            Capture
          </Button>
        </>
      }
    >
      <NumberField aria-label="Seed" label="Seed" value={seed} min={0} max={2147483647} step={1} onChange={setSeed} onCommit={setSeed} />
    </Dialog>
  )
}

/** Studio tab: the big capture view, the capture button and history, and the settings inspector. */
export function Studio() {
  const stage = useRef<HTMLDivElement>(null)
  const push = useData((d) => d.push)
  const capturing = useData((d) => d.capturing)
  const last = useData((d) => d.history[0])
  const [seedOpen, setSeedOpen] = useState(false)
  const [meta, setMeta] = useState<CaptureMeta | null>(null)

  const onFrame = useCallback(
    (f: DrawnFrame) => {
      const m = asCaptureMeta(f.meta)
      if (!m) return
      setMeta(m)
      let thumb: string | undefined
      try {
        const src = stage.current?.querySelector('canvas')
        if (src && src.width > 0) {
          const c = document.createElement('canvas')
          c.width = THUMB.w * 2
          c.height = THUMB.h * 2
          c.getContext('2d')!.drawImage(src, 0, 0, c.width, c.height)
          thumb = c.toDataURL('image/jpeg', 0.8)
        }
      } catch {
        /* no thumbnail: the chip still shows the meta */
      }
      const entry: CaptureEntry = { seq: m.capture_seq, meta: m, thumb }
      push(entry)
    },
    [push],
  )

  return (
    <div className={s.studio}>
      <div className={s.studioMain}>
        <div className={s.stageBox}>
          <div ref={stage} className={s.stage} data-testid="studio-stage" data-seq={meta?.capture_seq}>
            <StreamCanvas streamKey="data.victim" fit="contain" className={s.studioCanvas} onFrame={onFrame} overlay={(m) => <Overlay meta={m} />} />
            {!meta && (
              <div className={s.stageHint}>
                <Camera size={20} />
                <span>
                  Press <KeyHint keys="N" /> to capture a victim view
                </span>
              </div>
            )}
          </div>
        </div>
        <div className={s.captureBar}>
          <div className={s.captureBtns}>
            <Button variant="primary" icon={<Camera />} loading={capturing} onClick={() => void capture()} data-testid="studio-capture">
              Capture <KeyHint keys="N" inverted />
            </Button>
            <Menu
              align="start"
              trigger={<Button aria-label="More capture options" icon={<ChevronDown />} data-testid="studio-capture-menu" />}
              items={[
                { label: 'Capture with seed…', icon: <Camera />, onSelect: () => setSeedOpen(true) },
                { label: 'Repeat last seed', icon: <Repeat />, disabled: !last, onSelect: () => last && void capture(last.meta.seed) },
              ]}
            />
          </div>
          {meta ? <Chips meta={meta} /> : <span className={s.muted}>No capture yet</span>}
        </div>
        <Filmstrip onRepeat={(seed) => void capture(seed)} />
      </div>
      <StudioInspector />
      {seedOpen && <SeedDialog open onOpenChange={setSeedOpen} initial={last?.meta.seed ?? 123} />}
    </div>
  )
}
