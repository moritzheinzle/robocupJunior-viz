import * as RS from '@radix-ui/react-switch'
import { useId, type ReactNode } from 'react'
import { cx } from '../cx'
import s from './Switch.module.css'

export interface SwitchProps {
  checked: boolean
  onChange: (v: boolean) => void
  label?: ReactNode
  disabled?: boolean
  id?: string
  'aria-label'?: string
  className?: string
}

export function Switch({ checked, onChange, label, disabled, id, className, ...rest }: SwitchProps) {
  const auto = useId()
  const sid = id ?? auto
  return (
    <span className={cx(s.wrap, className)}>
      <RS.Root
        id={sid}
        checked={checked}
        onCheckedChange={onChange}
        disabled={disabled}
        className={s.root}
        aria-label={rest['aria-label']}
      >
        <RS.Thumb className={s.thumb} />
      </RS.Root>
      {label && (
        <label htmlFor={sid} className={s.label}>
          {label}
        </label>
      )}
    </span>
  )
}
