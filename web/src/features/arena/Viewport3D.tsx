import { useCallback, useEffect, useRef, useState } from 'react'
import { KeyHint, cx } from '../../ds'
import { useHotkey, useScope } from '../../lib/hotkeys'
import { noteFrameAck, sendInput } from '../../ws/input'
import { StreamCanvas } from '../stream/StreamCanvas'
import { useViewportInput } from './useViewportInput'
import s from './Arena.module.css'

const DRIVE_KEYS = ['w', 'a', 's', 'd', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']

/** The server-rendered 3D view. Mouse orbits/pans/zooms; WASD or arrows drive while hovered or focused. */
export function Viewport3D() {
  const [hovered, setHovered] = useState(false)
  const [focused, setFocused] = useState(false)
  const active = hovered || focused
  const viewport = useRef<HTMLDivElement>(null)
  const held = useRef(new Set<string>())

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
  useViewportInput(viewport, () => viewport.current?.focus({ preventScroll: true }))

  return (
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
          <span>
            Drag <b>orbit</b>
          </span>
          <span>
            Right-drag <b>pan</b>
          </span>
          <span>
            Scroll <b>zoom</b>
          </span>
          <span className={s.keys}>
            <KeyHint keys={['W', 'A', 'S', 'D']} /> {active ? 'drive' : 'drive (hover)'}
          </span>
        </div>
      </StreamCanvas>
    </div>
  )
}
