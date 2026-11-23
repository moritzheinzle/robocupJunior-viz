import type { ReactNode } from 'react'
import { cx } from '../cx'
import s from './EmptyState.module.css'

export interface EmptyStateProps {
  icon?: ReactNode
  title: string
  description?: ReactNode
  action?: ReactNode
  className?: string
}

export function EmptyState({ icon, title, description, action, className }: EmptyStateProps) {
  return (
    <div className={cx(s.root, className)}>
      {icon && <div className={s.icon}>{icon}</div>}
      <div className={s.title}>{title}</div>
      {description && <div className={s.desc}>{description}</div>}
      {action && <div className={s.action}>{action}</div>}
    </div>
  )
}
