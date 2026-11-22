import * as RP from '@radix-ui/react-popover'
import type { ReactElement, ReactNode } from 'react'
import s from './Popover.module.css'

export interface PopoverProps {
  trigger: ReactElement
  children: ReactNode
  side?: 'top' | 'right' | 'bottom' | 'left'
  align?: 'start' | 'center' | 'end'
  open?: boolean
  onOpenChange?: (o: boolean) => void
}

export function Popover({ trigger, children, side = 'bottom', align = 'start', open, onOpenChange }: PopoverProps) {
  return (
    <RP.Root open={open} onOpenChange={onOpenChange}>
      <RP.Trigger asChild>{trigger}</RP.Trigger>
      <RP.Portal>
        <RP.Content className={s.content} side={side} align={align} sideOffset={6} collisionPadding={8}>
          {children}
        </RP.Content>
      </RP.Portal>
    </RP.Root>
  )
}
