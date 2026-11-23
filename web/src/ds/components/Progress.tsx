import { cx } from '../cx'
import s from './Progress.module.css'

export interface ProgressProps {
  /** 0..1. Omit (or pass null) for an indeterminate bar. */
  value?: number | null
  label?: string
  className?: string
}

export function Progress({ value, label, className }: ProgressProps) {
  const det = value != null
  const pct = det ? Math.min(1, Math.max(0, value)) * 100 : 0
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={det ? Math.round(pct) : undefined}
      className={cx(s.track, className)}
    >
      <div className={cx(s.bar, !det && s.indeterminate)} style={det ? { width: `${pct}%` } : undefined} />
    </div>
  )
}
