import type { ReactNode } from 'react'
import { cx } from '../cx'
import s from './Badge.module.css'

export interface BadgeProps {
  variant?: 'neutral' | 'outline' | 'danger'
  /** Leading status dot (inherits the text colour unless `dotColor` is given). */
  dot?: boolean
  dotColor?: string
  children: ReactNode
  className?: string
}

export function Badge({ variant = 'neutral', dot, dotColor, children, className }: BadgeProps) {
  return (
    <span className={cx(s.badge, s[variant], className)}>
      {dot && <span className={s.dot} style={dotColor ? { background: dotColor } : undefined} aria-hidden />}
      {children}
    </span>
  )
}
