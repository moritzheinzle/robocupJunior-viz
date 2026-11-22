import * as RT from '@radix-ui/react-tabs'
import type { ReactNode } from 'react'
import { cx } from '../cx'
import s from './Tabs.module.css'

export interface TabItem {
  value: string
  label: ReactNode
  content?: ReactNode
  disabled?: boolean
}

export interface TabsProps {
  value: string
  onChange: (v: string) => void
  items: TabItem[]
  /** Right-aligned content in the tab bar. */
  actions?: ReactNode
  className?: string
}

export function Tabs({ value, onChange, items, actions, className }: TabsProps) {
  return (
    <RT.Root value={value} onValueChange={onChange} className={cx(s.root, className)}>
      <div className={s.bar}>
        <RT.List className={s.list}>
          {items.map((t) => (
            <RT.Trigger key={t.value} value={t.value} disabled={t.disabled} className={s.trigger}>
              {t.label}
            </RT.Trigger>
          ))}
        </RT.List>
        {actions && <div className={s.actions}>{actions}</div>}
      </div>
      {items.map(
        (t) =>
          t.content !== undefined && (
            <RT.Content key={t.value} value={t.value} className={s.panel}>
              {t.content}
            </RT.Content>
          ),
      )}
    </RT.Root>
  )
}
