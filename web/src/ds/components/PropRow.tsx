import { RotateCcw } from 'lucide-react'
import type { ReactNode } from 'react'
import { cx } from '../cx'
import { IconButton } from './IconButton'
import s from './PropRow.module.css'

export interface PropRowProps {
  label: ReactNode
  /** Secondary text under the label. */
  hint?: ReactNode
  children: ReactNode
  /** Shows the reset button when the value differs from its default. */
  modified?: boolean
  onReset?: () => void
  className?: string
}

export function PropRow({ label, hint, children, modified, onReset, className }: PropRowProps) {
  return (
    <div className={cx(s.row, className)}>
      <div className={s.label}>
        <span className={s.name}>{label}</span>
        {hint && <span className={s.hint}>{hint}</span>}
      </div>
      <div className={s.control}>{children}</div>
      <div className={s.reset}>
        {onReset && modified && (
          <IconButton size="sm" label="Reset to default" icon={<RotateCcw />} onClick={onReset} />
        )}
      </div>
    </div>
  )
}
