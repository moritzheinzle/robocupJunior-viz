import { useCallback, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react'
import { cx } from '../cx'
import s from './SplitPane.module.css'

export interface SplitPaneProps {
  /** Exactly two panes. */
  children: [ReactNode, ReactNode]
  direction?: 'horizontal' | 'vertical'
  /** Initial size of the first pane in px. */
  defaultSize?: number
  min?: number
  max?: number
  /** Which pane keeps the fixed (draggable, persisted) size; the other one fills. */
  fixed?: 'first' | 'second'
  /** Hides the second pane and the handle; the first pane then fills (the tree stays the same, so nothing remounts). */
  collapsed?: boolean
  /** localStorage key; the size is persisted when given. */
  storageKey?: string
  className?: string
}

function load(key: string | undefined, fallback: number): number {
  if (!key) return fallback
  try {
    const v = Number(localStorage.getItem(`rcj.split.${key}`))
    return Number.isFinite(v) && v > 0 ? v : fallback
  } catch {
    return fallback
  }
}

export function SplitPane({
  children,
  direction = 'horizontal',
  defaultSize = 280,
  min = 120,
  max = 900,
  storageKey,
  fixed = 'first',
  collapsed = false,
  className,
}: SplitPaneProps) {
  const [size, setSize] = useState(() => Math.min(max, Math.max(min, load(storageKey, defaultSize))))
  const drag = useRef<{ p: number; s: number } | null>(null)
  const horiz = direction === 'horizontal'
  const sign = fixed === 'second' ? -1 : 1 // dragging the handle towards the fixed pane shrinks it

  const apply = useCallback(
    (v: number, persist: boolean) => {
      const n = Math.min(max, Math.max(min, Math.round(v)))
      setSize(n)
      if (persist && storageKey) {
        try {
          localStorage.setItem(`rcj.split.${storageKey}`, String(n))
        } catch {
          /* ignore */
        }
      }
    },
    [min, max, storageKey],
  )

  const onDown = (e: PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { p: horiz ? e.clientX : e.clientY, s: size }
  }
  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    if (drag.current) apply(drag.current.s + sign * ((horiz ? e.clientX : e.clientY) - drag.current.p), false)
  }
  const onUp = () => {
    if (drag.current) apply(size, true)
    drag.current = null
  }
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 40 : 10
    const dec = horiz ? 'ArrowLeft' : 'ArrowUp'
    const inc = horiz ? 'ArrowRight' : 'ArrowDown'
    if (e.key === dec) {
      e.preventDefault()
      apply(size - sign * step, true)
    } else if (e.key === inc) {
      e.preventDefault()
      apply(size + sign * step, true)
    } else if (e.key === 'Home') {
      e.preventDefault()
      apply(min, true)
    } else if (e.key === 'End') {
      e.preventDefault()
      apply(max, true)
    }
  }

  return (
    <div className={cx(s.root, horiz ? s.h : s.v, className)}>
      <div className={cx(s.pane, (fixed === 'second' || collapsed) && s.fill)} style={fixed === 'first' && !collapsed ? { flex: `0 0 ${size}px` } : undefined}>
        {children[0]}
      </div>
      <div
        role="separator"
        tabIndex={0}
        aria-orientation={horiz ? 'vertical' : 'horizontal'}
        aria-valuenow={size}
        aria-valuemin={min}
        aria-valuemax={max}
        className={s.handle}
        hidden={collapsed}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        onDoubleClick={() => apply(defaultSize, true)}
        onKeyDown={onKey}
      />
      <div
        className={cx(s.pane, fixed === 'first' && s.fill)}
        hidden={collapsed}
        style={fixed === 'second' ? { flex: `0 0 ${size}px` } : undefined}
      >
        {children[1]}
      </div>
    </div>
  )
}

/** Forget every persisted pane size (the "Reset layout" command). Returns how many keys were removed. */
export function resetSplitSizes(): number {
  try {
    const keys = Object.keys(localStorage).filter((k) => k.startsWith('rcj.split.'))
    keys.forEach((k) => localStorage.removeItem(k))
    return keys.length
  } catch {
    return 0
  }
}
