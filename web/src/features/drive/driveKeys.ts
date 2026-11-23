import { activeScopes, isEditableTarget } from '../../lib/hotkeys'
import { useConnection } from '../../ws/socket'
import { sendInput } from '../../ws/input'
import { useDrive } from './driveStore'

const DRIVE_KEYS = new Set(['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'])
const norm = (e: KeyboardEvent) => e.key.toLowerCase()

/**
 * Global drive mode key handling. While drive mode is on, plain WASD / arrows steer in every section and are consumed
 * before any section shortcut (capture phase). Nothing steers while typing or while a dialog / the palette is open.
 * Releases are always sent, so the robot never keeps driving. The server keeps held keys in a set, so a key sent twice
 * (e.g. together with the Arena's hover driving) is harmless.
 */
export function installDriveKeys(): () => void {
  const held = new Set<string>()

  const release = () => {
    if (!held.size) return
    held.clear()
    sendInput({ t: 'input.blur' })
  }
  const down = (e: KeyboardEvent) => {
    if (!useDrive.getState().on || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return
    const k = norm(e)
    if (!DRIVE_KEYS.has(k) || isEditableTarget(e.target) || activeScopes().includes('dialog')) return
    e.preventDefault()
    e.stopImmediatePropagation()
    held.add(k)
    sendInput({ t: 'input.key', k, down: true })
  }
  const up = (e: KeyboardEvent) => {
    const k = norm(e)
    if (!held.delete(k)) return
    sendInput({ t: 'input.key', k, down: false })
  }
  const hidden = () => {
    if (document.hidden) release()
  }

  window.addEventListener('keydown', down, true)
  window.addEventListener('keyup', up, true)
  window.addEventListener('blur', release)
  document.addEventListener('visibilitychange', hidden)
  // drive mode switched off, or the socket dropped / came back: release
  const offStore = useDrive.subscribe((s, prev) => {
    if (prev.on && !s.on) release()
  })
  const offConn = useConnection.subscribe((s, prev) => {
    if (s.state !== prev.state) release()
  })
  return () => {
    window.removeEventListener('keydown', down, true)
    window.removeEventListener('keyup', up, true)
    window.removeEventListener('blur', release)
    document.removeEventListener('visibilitychange', hidden)
    offStore()
    offConn()
    release()
  }
}
