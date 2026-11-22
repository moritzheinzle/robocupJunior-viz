import { useSyncExternalStore } from 'react'

export type ThemeChoice = 'light' | 'dark' | 'system'
export type ResolvedTheme = 'light' | 'dark'

const KEY = 'rcj.theme'
const EVENT = 'rcj-theme'

function readStored(): ThemeChoice {
  try {
    const v = localStorage.getItem(KEY)
    if (v === 'light' || v === 'dark') return v
  } catch {
    /* storage unavailable */
  }
  return 'system'
}

export function getThemeChoice(): ThemeChoice {
  return readStored()
}

export function resolveTheme(choice: ThemeChoice = readStored()): ResolvedTheme {
  if (choice !== 'system') return choice
  return typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches
    ? 'dark'
    : 'light'
}

/** Apply a theme to <html data-theme>. 'system' removes the attribute (CSS then follows the OS). */
export function setTheme(choice: ThemeChoice): void {
  const root = document.documentElement
  if (choice === 'system') root.removeAttribute('data-theme')
  else root.setAttribute('data-theme', choice)
  try {
    if (choice === 'system') localStorage.removeItem(KEY)
    else localStorage.setItem(KEY, choice)
  } catch {
    /* ignore */
  }
  window.dispatchEvent(new Event(EVENT))
}

/** Call once at startup, before first render. */
export function initTheme(): void {
  const c = readStored()
  if (c !== 'system') document.documentElement.setAttribute('data-theme', c)
}

export function toggleTheme(): void {
  setTheme(resolveTheme() === 'dark' ? 'light' : 'dark')
}

function subscribe(cb: () => void): () => void {
  window.addEventListener(EVENT, cb)
  const mq = typeof matchMedia === 'function' ? matchMedia('(prefers-color-scheme: dark)') : null
  mq?.addEventListener?.('change', cb)
  return () => {
    window.removeEventListener(EVENT, cb)
    mq?.removeEventListener?.('change', cb)
  }
}

/** The currently effective theme; re-renders on change. */
export function useTheme(): ResolvedTheme {
  return useSyncExternalStore(subscribe, () => resolveTheme(), () => 'light')
}
