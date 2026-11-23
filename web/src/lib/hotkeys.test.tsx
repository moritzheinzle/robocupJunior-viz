// @vitest-environment jsdom
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Dialog } from '../ds/components/Dialog'
import { activeScopes, dispatchKey, registerHotkey, setSectionScope } from './hotkeys'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const press = (key: string, ctrlKey = false) => dispatchKey(new KeyboardEvent('keydown', { key, ctrlKey }))

describe('section hotkeys and dialogs', () => {
  const offs: (() => void)[] = []
  afterEach(() => {
    offs.splice(0).forEach((off) => off())
    setSectionScope(null)
  })

  it('an open Dialog blocks plain keys and Mod+Enter, and releases them when it closes', () => {
    setSectionScope('test')
    const capture = vi.fn()
    const start = vi.fn()
    const palette = vi.fn()
    offs.push(registerHotkey({ id: 't.capture', combo: 'C', scope: 'section:test', description: '', run: capture }))
    offs.push(registerHotkey({ id: 't.start', combo: 'Mod+Enter', scope: 'section:test', description: '', run: start }))
    offs.push(registerHotkey({ id: 't.palette', combo: 'Mod+K', scope: 'global', description: '', run: palette }))
    const host = document.createElement('div')
    const root = createRoot(host)
    const render = (open: boolean) => act(() => root.render(<Dialog open={open} onOpenChange={() => {}} title="Confirm" />))

    render(true)
    expect(activeScopes()).toContain('dialog')
    press('c')
    press('Enter', true)
    expect(capture).not.toHaveBeenCalled()
    expect(start).not.toHaveBeenCalled()
    press('k', true)
    expect(palette).toHaveBeenCalledOnce()

    render(false)
    expect(activeScopes()).not.toContain('dialog')
    press('c')
    press('Enter', true)
    expect(capture).toHaveBeenCalledOnce()
    expect(start).toHaveBeenCalledOnce()
    act(() => root.unmount())
  })
})
