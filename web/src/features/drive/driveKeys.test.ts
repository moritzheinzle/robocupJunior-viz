// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const sent: Record<string, unknown>[] = []
vi.mock('../../ws/input', () => ({
  sendInput: (m: Record<string, unknown>) => {
    sent.push(m)
    return true
  },
}))

import { installHotkeys, pushScope, registerHotkey } from '../../lib/hotkeys'
import { useConnection } from '../../ws/socket'
import { installDriveKeys } from './driveKeys'
import { useDrive } from './driveStore'

let off: (() => void)[] = []
const key = (type: 'keydown' | 'keyup', k: string, target: EventTarget = document.body) => {
  const e = new KeyboardEvent(type, { key: k, bubbles: true, cancelable: true })
  target.dispatchEvent(e)
  return e
}

beforeEach(() => {
  sent.length = 0
  useDrive.setState({ on: false })
  // installHotkeys first, as in the app: drive keys must still win (capture phase)
  off = [installHotkeys(), installDriveKeys()]
})
afterEach(() => {
  off.forEach((o) => o())
  document.body.innerHTML = ''
})

describe('drive keys', () => {
  it('does nothing for WASD while drive mode is off', () => {
    const e = key('keydown', 'w')
    key('keyup', 'w')
    expect(sent).toEqual([])
    expect(e.defaultPrevented).toBe(false)
  })

  it('always steers with arrow keys even when drive mode is off', () => {
    const e = key('keydown', 'ArrowUp')
    expect(e.defaultPrevented).toBe(true)
    key('keyup', 'ArrowUp')
    expect(sent).toEqual([
      { t: 'input.key', k: 'arrowup', down: true },
      { t: 'input.key', k: 'arrowup', down: false },
    ])
  })

  it('steers while on, consumes the key and releases on keyup', () => {
    useDrive.setState({ on: true })
    const section = vi.fn()
    const offSection = registerHotkey({ id: 't.w', combo: 'w', scope: 'global', description: 't', run: section })
    const e = key('keydown', 'W')
    expect(e.defaultPrevented).toBe(true)
    expect(section).not.toHaveBeenCalled()
    key('keyup', 'W')
    offSection()
    expect(sent).toEqual([
      { t: 'input.key', k: 'w', down: true },
      { t: 'input.key', k: 'w', down: false },
    ])
  })

  it('handles arrows', () => {
    useDrive.setState({ on: true })
    key('keydown', 'ArrowUp')
    expect(sent).toEqual([{ t: 'input.key', k: 'arrowup', down: true }])
  })

  it('ignores modified keys and other keys', () => {
    useDrive.setState({ on: true })
    document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'w', ctrlKey: true, bubbles: true }))
    key('keydown', 'x')
    expect(sent).toEqual([])
  })

  it('does not steer while typing, but still releases a held key', () => {
    useDrive.setState({ on: true })
    const input = document.createElement('input')
    document.body.append(input)
    const e = key('keydown', 'w', input)
    expect(sent).toEqual([])
    expect(e.defaultPrevented).toBe(false)
    key('keydown', 'w')
    input.focus()
    key('keyup', 'w', input)
    expect(sent.at(-1)).toEqual({ t: 'input.key', k: 'w', down: false })
  })

  it('does not steer while a dialog is open', () => {
    useDrive.setState({ on: true })
    const pop = pushScope('dialog')
    const e = key('keydown', 'a')
    pop()
    expect(sent).toEqual([])
    expect(e.defaultPrevented).toBe(false)
  })

  it('releases on window blur, only when something is held', () => {
    useDrive.setState({ on: true })
    window.dispatchEvent(new Event('blur'))
    expect(sent).toEqual([])
    key('keydown', 'w')
    window.dispatchEvent(new Event('blur'))
    expect(sent.at(-1)).toEqual({ t: 'input.blur' })
    // the late keyup is not sent twice
    key('keyup', 'w')
    expect(sent.filter((m) => m.down === false)).toEqual([])
  })

  it('releases when the tab is hidden', () => {
    useDrive.setState({ on: true })
    key('keydown', 's')
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => true })
    document.dispatchEvent(new Event('visibilitychange'))
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => false })
    expect(sent.at(-1)).toEqual({ t: 'input.blur' })
  })

  it('releases when drive mode is switched off', () => {
    useDrive.setState({ on: true })
    key('keydown', 'd')
    useDrive.getState().setOn(false)
    expect(sent.at(-1)).toEqual({ t: 'input.blur' })
  })

  it('releases on disconnect and reconnect', () => {
    useDrive.setState({ on: true })
    useConnection.setState({ state: 'open' })
    key('keydown', 'w')
    useConnection.setState({ state: 'reconnecting' })
    expect(sent.at(-1)).toEqual({ t: 'input.blur' })
    key('keydown', 'w')
    useConnection.setState({ state: 'open' })
    expect(sent.at(-1)).toEqual({ t: 'input.blur' })
  })

  it('sending a key twice is idempotent client-side (one release)', () => {
    useDrive.setState({ on: true })
    key('keydown', 'w')
    key('keydown', 'w')
    key('keyup', 'w')
    key('keyup', 'w')
    expect(sent.filter((m) => m.down === false)).toHaveLength(1)
  })
})
