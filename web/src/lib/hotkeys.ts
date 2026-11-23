import { useEffect, useRef } from 'react'

/** Scope stack, lowest to highest priority: global < section:<name> < viewport < dialog. */
export type Scope = 'global' | `section:${string}` | 'viewport' | 'dialog'

export interface Hotkey {
  id: string
  /** e.g. 'Mod+K', '1', '?', '[', 'Shift+R'. An array registers aliases. `Mod` is Ctrl (Cmd on macOS). */
  combo: string | string[]
  scope: Scope
  /** Extra condition checked at dispatch time. */
  when?: () => boolean
  description: string
  run: (e: KeyboardEvent) => void
  /** Fire plain keys even while typing in an input (e.g. Esc). */
  allowInInput?: boolean
}

interface Parsed {
  key: string
  mod: boolean
  alt: boolean
  shift: boolean
}

const registry = new Map<string, Hotkey>()
const listeners = new Set<() => void>()
let version = 0
const scopeStack: Scope[] = ['global']

function changed(): void {
  version++
  for (const l of listeners) l()
}

const ALIASES: Record<string, string> = { esc: 'escape', space: ' ', spacebar: ' ', up: 'arrowup', down: 'arrowdown', left: 'arrowleft', right: 'arrowright' }

export function parseCombo(combo: string): Parsed {
  const parts = combo.split('+')
  // A literal '+' key is written 'Mod++' / '+'
  let key = parts.pop() ?? ''
  if (key === '' && parts.length) key = '+'
  const mods = parts.filter(Boolean).map((p) => p.toLowerCase())
  const k = key.toLowerCase()
  return {
    key: ALIASES[k] ?? k,
    mod: mods.includes('mod') || mods.includes('ctrl') || mods.includes('cmd') || mods.includes('meta'),
    alt: mods.includes('alt'),
    shift: mods.includes('shift'),
  }
}

const isMac = () => typeof navigator !== 'undefined' && /mac|iphone|ipad/i.test(navigator.platform || navigator.userAgent)

/** Human-readable key labels for KeyHint, e.g. 'Mod+K' -> ['Ctrl', 'K']. */
export function formatCombo(combo: string): string[] {
  const p = parseCombo(combo)
  const out: string[] = []
  if (p.mod) out.push(isMac() ? '⌘' : 'Ctrl')
  if (p.alt) out.push(isMac() ? '⌥' : 'Alt')
  if (p.shift) out.push('Shift')
  const names: Record<string, string> = { escape: 'Esc', ' ': 'Space', arrowup: '↑', arrowdown: '↓', arrowleft: '←', arrowright: '→' }
  out.push(names[p.key] ?? (p.key.length === 1 ? p.key.toUpperCase() : p.key))
  return out
}

function matches(p: Parsed, e: KeyboardEvent): boolean {
  const mod = e.ctrlKey || e.metaKey
  if (p.mod !== mod || p.alt !== e.altKey) return false
  const key = e.key.toLowerCase()
  if (key !== p.key) return false
  // Shift is only significant for letters/digits/named keys; '?' and friends carry it implicitly.
  if (!p.shift && e.shiftKey && /^[a-z0-9]$/.test(key) ) return false
  if (p.shift && !e.shiftKey) return false
  return true
}

export function isEditableTarget(t: EventTarget | null): boolean {
  const el = t as HTMLElement | null
  if (!el || !el.tagName) return false
  const tag = el.tagName
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable
}

const rank = (s: Scope): number => (s === 'global' ? 0 : s.startsWith('section:') ? 1 : s === 'viewport' ? 2 : 3)

/** Scopes that are currently on the stack. */
export function activeScopes(): readonly Scope[] {
  return scopeStack
}

export function pushScope(scope: Scope): () => void {
  scopeStack.push(scope)
  changed()
  return () => {
    const i = scopeStack.lastIndexOf(scope)
    if (i > 0) scopeStack.splice(i, 1)
    changed()
  }
}

/** Replace the (single) section scope, e.g. when the route changes. */
export function setSectionScope(section: string | null): void {
  for (let i = scopeStack.length - 1; i > 0; i--) if (scopeStack[i].startsWith('section:')) scopeStack.splice(i, 1)
  if (section) scopeStack.splice(1, 0, `section:${section}`)
  changed()
}

export function registerHotkey(h: Hotkey): () => void {
  registry.set(h.id, h)
  changed()
  return () => {
    if (registry.get(h.id) === h) registry.delete(h.id)
    changed()
  }
}

export function listHotkeys(): Hotkey[] {
  return [...registry.values()]
}

export function subscribeHotkeys(cb: () => void): () => void {
  listeners.add(cb)
  return () => listeners.delete(cb)
}

export function hotkeysVersion(): number {
  return version
}

/** First combo of a registered hotkey (for hints), or undefined. */
export function comboOf(id: string): string | undefined {
  const c = registry.get(id)?.combo
  return Array.isArray(c) ? c[0] : c
}

/** Find and run the best binding for a key event. Returns true when one handled it. */
export function dispatchKey(e: KeyboardEvent): boolean {
  if (e.isComposing) return false
  const editable = isEditableTarget(e.target)
  const dialog = scopeStack.includes('dialog')
  let best: Hotkey | null = null
  for (const h of registry.values()) {
    if (!scopeStack.includes(h.scope)) continue
    const combos = Array.isArray(h.combo) ? h.combo : [h.combo]
    const hit = combos.map(parseCombo).find((p) => matches(p, e))
    if (!hit) continue
    const plain = !hit.mod && !hit.alt
    if (plain && editable && !h.allowInInput) continue
    // While a dialog is open only dialog bindings and Mod+ combos stay live, except Mod+Enter, which starts section jobs.
    if (dialog && h.scope !== 'dialog' && (plain || hit.key === 'enter')) continue
    if (h.when && !h.when()) continue
    if (!best || rank(h.scope) >= rank(best.scope)) best = h
  }
  if (!best) return false
  e.preventDefault()
  best.run(e)
  return true
}

/** Attach the global keydown listener. Returns the disposer. */
export function installHotkeys(target: Window | Document = window): () => void {
  const fn = (e: Event) => void dispatchKey(e as KeyboardEvent)
  target.addEventListener('keydown', fn)
  return () => target.removeEventListener('keydown', fn)
}

/** Register a hotkey for the lifetime of a component; `run`/`when` may close over fresh state. */
export function useHotkey(h: Hotkey): void {
  const ref = useRef(h)
  ref.current = h
  const combo = Array.isArray(h.combo) ? h.combo.join('|') : h.combo
  useEffect(
    () =>
      registerHotkey({
        ...ref.current,
        when: () => ref.current.when?.() ?? true,
        run: (e) => ref.current.run(e),
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [h.id, combo, h.scope],
  )
}

/** Push a scope while mounted (and `active`), e.g. 'viewport' while a canvas is hovered or 'dialog' for an overlay. */
export function useScope(scope: Scope, active = true): void {
  useEffect(() => (active ? pushScope(scope) : undefined), [scope, active])
}
