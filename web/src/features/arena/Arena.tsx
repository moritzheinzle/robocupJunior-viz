import { Camera, Pause, Play, RotateCcw } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { HeaderActions, StatusSlot } from '../../app/slots'
import type { components } from '../../api/schema'
import { Button, IconButton, KeyHint, cx } from '../../ds'
import { formatMs } from '../../lib/format'
import { useHotkey, useScope } from '../../lib/hotkeys'
import { registerCommand } from '../../lib/commands'
import { noteFrameAck, sendInput, useLatency } from '../../ws/input'
import { useTopic } from '../../ws/topics'
import { StreamCanvas } from '../stream/StreamCanvas'
import { useViewportInput } from './useViewportInput'
import s from './Arena.module.css'

type ArenaState = components['schemas']['ArenaState']

const DRIVE_KEYS = ['w', 'a', 's', 'd', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']

export function Arena() {
  const state = useTopic<ArenaState>('arena.state')
  const [cams, setCams] = useState(true)
  const [hovered, setHovered] = useState(false)
  const [focused, setFocused] = useState(false)
  const active = hovered || focused
  const viewport = useRef<HTMLDivElement>(null)
  const held = useRef(new Set<string>())

  const auto = state?.nav.auto ?? false
  const toggleAuto = useCallback(() => sendInput({ t: 'input.auto' }), [])
  const reset = useCallback(() => sendInput({ t: 'input.reset' }), [])
  const toggleCams = useCallback(() => setCams((c) => !c), [])

  // WASD / arrows drive only while the viewport is hovered or focused (viewport scope); keys are released on leave/blur.
  useScope('viewport', active)
  const release = useCallback(() => {
    if (held.current.size) sendInput({ t: 'input.blur' })
    held.current.clear()
  }, [])
  useEffect(() => {
    if (!active) release()
  }, [active, release])
  useEffect(() => {
    const up = (e: KeyboardEvent) => {
      const k = e.key.length === 1 ? e.key.toLowerCase() : e.key
      if (!held.current.delete(k)) return
      sendInput({ t: 'input.key', k: k.toLowerCase(), down: false })
    }
    window.addEventListener('keyup', up)
    window.addEventListener('blur', release)
    return () => {
      window.removeEventListener('keyup', up)
      window.removeEventListener('blur', release)
      release()
    }
  }, [release])
  useHotkey({
    id: 'arena.drive',
    combo: DRIVE_KEYS,
    scope: 'viewport',
    description: 'Drive the robot (hold)',
    run: (e) => {
      const k = e.key.length === 1 ? e.key.toLowerCase() : e.key
      if (held.current.has(k)) return
      held.current.add(k)
      sendInput({ t: 'input.key', k: k.toLowerCase(), down: true })
    },
  })

  useEffect(
    () => {
      const offs = [
        registerCommand({ id: 'arena.auto', title: 'Toggle auto-explore', group: 'Arena', hotkey: 'Space', hotkeyScope: 'section:arena', run: toggleAuto }),
        registerCommand({ id: 'arena.reset', title: 'Reset robot to spawn', group: 'Arena', hotkey: 'R', hotkeyScope: 'section:arena', run: reset }),
        registerCommand({ id: 'arena.cams', title: 'Show/hide fisheye cameras', group: 'Arena', hotkey: 'C', hotkeyScope: 'section:arena', run: toggleCams }),
      ]
      return () => offs.forEach((o) => o())
    },
    [toggleAuto, reset, toggleCams],
  )

  useViewportInput(viewport, () => viewport.current?.focus({ preventScroll: true }))

  const latency = useLatency((l) => l.avg)
  const cov = state?.coverage

  return (
    <div className={s.arena}>
      <HeaderActions>
        <IconButton label="Fisheye cameras" icon={<Camera />} keys="C" active={cams} onClick={toggleCams} size="sm" variant="default" />
        <Button size="sm" icon={<RotateCcw />} onClick={reset} data-testid="arena-reset">
          Reset
        </Button>
        <Button size="sm" variant={auto ? 'default' : 'primary'} icon={auto ? <Pause /> : <Play />} onClick={toggleAuto} data-testid="arena-auto">
          {auto ? 'Pause' : 'Auto-explore'}
        </Button>
      </HeaderActions>
      <StatusSlot>
        <span className="tnum" data-testid="arena-nav">{state?.nav.state ?? '–'}</span>
        {cov && <span className="tnum">Coverage {Math.round(cov.pct)}%</span>}
        <span className="tnum" data-testid="latency" title="Key to frame latency (average)">
          Key→frame {formatMs(latency)}
        </span>
      </StatusSlot>

      <div
        ref={viewport}
        className={cx(s.viewport, active && s.active)}
        tabIndex={0}
        data-testid="viewport"
        onPointerEnter={() => setHovered(true)}
        onPointerLeave={() => setHovered(false)}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
      >
        <StreamCanvas streamKey="arena.main" fit="cover" interactive className={s.main} onFrame={(f) => noteFrameAck(f.header.ackInputSeq)}>
          <div className={s.hint}>
            <span>Drag <b>orbit</b></span>
            <span>Right-drag <b>pan</b></span>
            <span>Scroll <b>zoom</b></span>
            <span className={s.keys}>
              <KeyHint keys={['W', 'A', 'S', 'D']} /> {active ? 'drive' : 'drive (hover)'}
            </span>
          </div>
        </StreamCanvas>
      </div>

      {cams && (
        <div className={s.strip} data-testid="cam-strip">
          <StreamCanvas streamKey="arena.cam.left" fit="contain" className={s.cam}>
            <span className={s.camLabel}>Left</span>
          </StreamCanvas>
          <StreamCanvas streamKey="arena.cam.right" fit="contain" className={s.cam}>
            <span className={s.camLabel}>Right</span>
          </StreamCanvas>
        </div>
      )}
    </div>
  )
}
