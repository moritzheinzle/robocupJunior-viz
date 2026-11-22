import * as DM from '@radix-ui/react-dropdown-menu'
import type { ReactElement, ReactNode } from 'react'
import { KeyHint } from './KeyHint'
import s from './Menu.module.css'

export type MenuEntry =
  | { type?: 'item'; label: string; icon?: ReactNode; keys?: string | string[]; danger?: boolean; disabled?: boolean; onSelect: () => void }
  | { type: 'separator' }

export interface MenuProps {
  trigger: ReactElement
  items: MenuEntry[]
  align?: 'start' | 'center' | 'end'
}

export function Menu({ trigger, items, align = 'start' }: MenuProps) {
  return (
    <DM.Root>
      <DM.Trigger asChild>{trigger}</DM.Trigger>
      <DM.Portal>
        <DM.Content className={s.content} align={align} sideOffset={4} collisionPadding={8}>
          {items.map((it, i) =>
            it.type === 'separator' ? (
              <DM.Separator key={i} className={s.sep} />
            ) : (
              <DM.Item
                key={i}
                className={s.item}
                data-danger={it.danger || undefined}
                disabled={it.disabled}
                onSelect={it.onSelect}
              >
                {it.icon && <span className={s.icon}>{it.icon}</span>}
                <span className={s.label}>{it.label}</span>
                {it.keys && <KeyHint keys={it.keys} />}
              </DM.Item>
            ),
          )}
        </DM.Content>
      </DM.Portal>
    </DM.Root>
  )
}
