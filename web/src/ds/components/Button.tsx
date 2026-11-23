import type { ComponentProps, ReactNode } from 'react'
import { cx } from '../cx'
import s from './Button.module.css'

export type ButtonVariant = 'default' | 'primary' | 'ghost' | 'danger'
export type ButtonSize = 'sm' | 'md'

export interface ButtonProps extends ComponentProps<'button'> {
  variant?: ButtonVariant
  size?: ButtonSize
  loading?: boolean
  /** Leading icon. */
  icon?: ReactNode
  /** Trailing icon. */
  iconRight?: ReactNode
}

export function Button({
  variant = 'default',
  size = 'md',
  loading = false,
  icon,
  iconRight,
  className,
  children,
  disabled,
  type = 'button',
  ...rest
}: ButtonProps) {
  return (
    <button
      type={type}
      className={cx(s.button, s[variant], s[size], loading && s.loading, className)}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      {...rest}
    >
      {loading ? <span className={s.spinner} aria-hidden /> : icon ? <span className={s.icon}>{icon}</span> : null}
      {children != null && <span className={s.label}>{children}</span>}
      {iconRight && <span className={s.icon}>{iconRight}</span>}
    </button>
  )
}
