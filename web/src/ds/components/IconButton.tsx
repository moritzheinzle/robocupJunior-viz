import type { ComponentProps, ReactNode } from 'react'
import { cx } from '../cx'
import { KeyHint } from './KeyHint'
import { Tooltip } from './Tooltip'
import s from './IconButton.module.css'

export interface IconButtonProps extends Omit<ComponentProps<'button'>, 'children'> {
  /** Accessible name; also the tooltip text. */
  label: string
  icon: ReactNode
  /** Shortcut shown in the tooltip. */
  keys?: string | string[]
  size?: 'sm' | 'md'
  variant?: 'default' | 'ghost' | 'danger'
  /** Pressed / toggled-on state. */
  active?: boolean
}

export function IconButton({
  label,
  icon,
  keys,
  size = 'md',
  variant = 'ghost',
  active,
  className,
  type = 'button',
  ...rest
}: IconButtonProps) {
  return (
    <Tooltip
      content={
        <>
          {label}
          {keys && <KeyHint keys={keys} inverted />}
        </>
      }
    >
      <button
        type={type}
        aria-label={label}
        aria-pressed={active}
        className={cx(s.btn, s[size], s[variant], active && s.active, className)}
        {...rest}
      >
        {icon}
      </button>
    </Tooltip>
  )
}
