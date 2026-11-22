import * as RS from '@radix-ui/react-select'
import { Check, ChevronDown } from 'lucide-react'
import { cx } from '../cx'
import s from './Select.module.css'

export interface SelectOption {
  value: string
  label: string
  disabled?: boolean
}

export interface SelectProps {
  value: string
  onChange: (v: string) => void
  options: SelectOption[]
  placeholder?: string
  size?: 'sm' | 'md'
  disabled?: boolean
  id?: string
  'aria-label'?: string
  className?: string
}

export function Select({
  value,
  onChange,
  options,
  placeholder = 'Select…',
  size = 'md',
  disabled,
  id,
  className,
  ...rest
}: SelectProps) {
  return (
    <RS.Root value={value} onValueChange={onChange} disabled={disabled}>
      <RS.Trigger id={id} aria-label={rest['aria-label']} className={cx(s.trigger, s[size], className)}>
        <RS.Value placeholder={placeholder} />
        <RS.Icon className={s.chevron}>
          <ChevronDown size={14} />
        </RS.Icon>
      </RS.Trigger>
      <RS.Portal>
        <RS.Content className={s.content} position="popper" sideOffset={4}>
          <RS.Viewport className={s.viewport}>
            {options.map((o) => (
              <RS.Item key={o.value} value={o.value} disabled={o.disabled} className={s.item}>
                <RS.ItemText>{o.label}</RS.ItemText>
                <RS.ItemIndicator className={s.check}>
                  <Check size={13} />
                </RS.ItemIndicator>
              </RS.Item>
            ))}
          </RS.Viewport>
        </RS.Content>
      </RS.Portal>
    </RS.Root>
  )
}
