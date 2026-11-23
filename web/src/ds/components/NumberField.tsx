import { useId, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import { cx } from '../cx'
import s from './NumberField.module.css'

export interface NumberFieldProps {
  value: number
  /** Fires on every change (typing is only applied on Enter/blur; arrows and scrubbing fire continuously). */
  onChange: (v: number) => void
  /** Fires once when an edit is finished (blur/Enter, arrow key, end of a scrub). */
  onCommit?: (v: number) => void
  min?: number
  max?: number
  step?: number
  unit?: string
  /** Label; dragging it horizontally scrubs the value. */
  label?: string
  /** Decimals shown; defaults to the precision of `step`. */
  precision?: number
  size?: 'sm' | 'md'
  disabled?: boolean
  'aria-label'?: string
  className?: string
}

function decimalsOf(step: number): number {
  const t = String(step)
  const i = t.indexOf('.')
  return i < 0 ? 0 : t.length - i - 1
}

export function NumberField({
  value,
  onChange,
  onCommit,
  min = -Infinity,
  max = Infinity,
  step = 1,
  unit,
  label,
  precision,
  size = 'md',
  disabled,
  className,
  ...rest
}: NumberFieldProps) {
  const id = useId()
  const dec = precision ?? decimalsOf(step)
  const [draft, setDraft] = useState<string | null>(null)
  const scrub = useRef<{ x: number; v: number; last: number } | null>(null)

  const clamp = (v: number) => Math.min(max, Math.max(min, v))
  const snap = (v: number) => Number(clamp(Math.round(v / step) * step).toFixed(Math.max(dec, 0)))
  const fmt = (v: number) => v.toFixed(dec)

  const commitDraft = () => {
    if (draft == null) return
    const n = parseFloat(draft.replace(',', '.'))
    setDraft(null)
    if (Number.isFinite(n)) {
      const v = Number(clamp(n).toFixed(Math.max(dec, 0)))
      if (v !== value) onChange(v)
      onCommit?.(v)
    }
  }

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault()
      const mult = e.shiftKey ? 10 : e.altKey ? 0.1 : 1
      const v = snap(value + (e.key === 'ArrowUp' ? 1 : -1) * step * mult)
      setDraft(null)
      onChange(v)
      onCommit?.(v)
    } else if (e.key === 'Enter') {
      commitDraft()
    } else if (e.key === 'Escape') {
      setDraft(null)
    }
  }

  const onScrubDown = (e: PointerEvent<HTMLLabelElement>) => {
    if (disabled || e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    scrub.current = { x: e.clientX, v: value, last: value }
  }
  const onScrubMove = (e: PointerEvent<HTMLLabelElement>) => {
    const sc = scrub.current
    if (!sc) return
    const px = e.shiftKey ? 0.5 : e.altKey ? 8 : 2 // pixels per step
    const v = snap(sc.v + Math.round((e.clientX - sc.x) / px) * step)
    if (v !== sc.last) {
      sc.last = v
      onChange(v)
    }
  }
  const onScrubUp = () => {
    const sc = scrub.current
    scrub.current = null
    if (sc && sc.last !== sc.v) onCommit?.(sc.last)
  }

  return (
    <div className={cx(s.field, s[size], disabled && s.disabled, className)}>
      {label && (
        <label
          htmlFor={id}
          className={s.label}
          onPointerDown={onScrubDown}
          onPointerMove={onScrubMove}
          onPointerUp={onScrubUp}
          onPointerCancel={onScrubUp}
        >
          {label}
        </label>
      )}
      <input
        id={id}
        className={s.input}
        inputMode="decimal"
        value={draft ?? fmt(value)}
        disabled={disabled}
        aria-label={rest['aria-label'] ?? (label ? undefined : 'value')}
        onFocus={(e) => e.currentTarget.select()}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commitDraft}
        onKeyDown={onKeyDown}
      />
      {unit && <span className={s.unit}>{unit}</span>}
    </div>
  )
}
