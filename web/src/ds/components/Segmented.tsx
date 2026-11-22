import * as TG from '@radix-ui/react-toggle-group'
import type { ReactNode } from 'react'
import { cx } from '../cx'
import s from './Segmented.module.css'

export interface SegmentedOption<T extends string> {
  value: T
  label?: ReactNode
  icon?: ReactNode
  disabled?: boolean
  /** Accessible name (needed for icon-only options). */
  title?: string
}

export interface SegmentedProps<T extends string> {
  value: T
  onChange: (v: T) => void
  options: SegmentedOption<T>[]
  size?: 'sm' | 'md'
  'aria-label'?: string
  className?: string
}

export function Segmented<T extends string>({
  value,
  onChange,
  options,
  size = 'md',
  className,
  ...rest
}: SegmentedProps<T>) {
  return (
    <TG.Root
      type="single"
      value={value}
      // Radix emits '' when the active item is clicked again; a segmented control always has a value.
      onValueChange={(v) => v && onChange(v as T)}
      className={cx(s.root, s[size], className)}
      aria-label={rest['aria-label']}
    >
      {options.map((o) => (
        <TG.Item
          key={o.value}
          value={o.value}
          disabled={o.disabled}
          aria-label={o.title}
          title={o.title}
          className={s.item}
        >
          {o.icon}
          {o.label}
        </TG.Item>
      ))}
    </TG.Root>
  )
}
