import type { ReactNode } from 'react'
import { ArrowDownRight, ArrowUpRight } from 'lucide-react'
import { cx } from '../cx'
import s from './Stat.module.css'

export interface StatProps {
  label: string
  value: ReactNode
  unit?: string
  /** Signed change, rendered with an arrow (greys only; arrows carry the direction). */
  delta?: number
  deltaLabel?: string
  className?: string
}

export function Stat({ label, value, unit, delta, deltaLabel, className }: StatProps) {
  return (
    <div className={cx(s.stat, className)}>
      <div className={s.label}>{label}</div>
      <div className={s.value}>
        {value}
        {unit && <span className={s.unit}>{unit}</span>}
      </div>
      {delta != null && (
        <div className={s.delta}>
          {delta >= 0 ? <ArrowUpRight size={12} /> : <ArrowDownRight size={12} />}
          <span>
            {delta > 0 ? '+' : ''}
            {delta}
          </span>
          {deltaLabel && <span className={s.deltaLabel}>{deltaLabel}</span>}
        </div>
      )}
    </div>
  )
}
