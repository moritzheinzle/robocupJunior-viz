import { cx } from '../cx'
import s from './Spinner.module.css'

export interface SpinnerProps {
  size?: number
  className?: string
  label?: string
}

/** Inline activity indicator; inherits the text colour. */
export function Spinner({ size = 12, className, label }: SpinnerProps) {
  return (
    <span
      role={label ? 'status' : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      className={cx(s.spinner, className)}
      style={{ width: size, height: size }}
    />
  )
}
