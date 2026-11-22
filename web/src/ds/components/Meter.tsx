import { cx } from '../cx'
import s from './Meter.module.css'

export interface MeterProps {
  label?: string
  value: number
  min?: number
  max: number
  /** Marker position. The fill turns `danger` when value <= threshold (e.g. a ToF "near" limit). */
  threshold?: number
  unit?: string
  precision?: number
  className?: string
}

export function Meter({ label, value, min = 0, max, threshold, unit, precision = 0, className }: MeterProps) {
  const span = max - min || 1
  const pct = (v: number) => Math.min(100, Math.max(0, ((v - min) / span) * 100))
  const near = threshold != null && value <= threshold
  return (
    <div className={cx(s.meter, className)}>
      {label && <span className={s.label}>{label}</span>}
      <div
        className={s.track}
        role="meter"
        aria-label={label}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
      >
        <div className={cx(s.fill, near && s.near)} style={{ width: `${pct(value)}%` }} />
        {threshold != null && <div className={s.marker} style={{ left: `${pct(threshold)}%` }} />}
      </div>
      <span className={cx(s.value, near && s.nearText)}>
        {value.toFixed(precision)}
        {unit && <span className={s.unit}>{unit}</span>}
      </span>
    </div>
  )
}
