import * as RP from '@radix-ui/react-popover'
import { cx } from '../cx'
import type { ReactElement, ReactNode } from 'react'
import s from './Popover.module.css'

export interface PopoverProps {
  trigger: ReactElement
  children: ReactNode
  side?: 'top' | 'right' | 'bottom' | 'left'
  align?: 'start' | 'center' | 'end'
  open?: boolean
  onOpenChange?: (o: boolean) => void
  /** Content width in px (default: fits content, 200-360). */
  width?: number
  /** Inner padding; false for list-like content that manages its own spacing. */
  padded?: boolean
}

export function Popover({ trigger, children, side = 'bottom', align = 'start', open, onOpenChange, width, padded = true }: PopoverProps) {
  return (
    <RP.Root open={open} onOpenChange={onOpenChange}>
      <RP.Trigger asChild>{trigger}</RP.Trigger>
      <RP.Portal>
        <RP.Content className={cx(s.content, !padded && s.flush)} style={width ? { width, maxWidth: 'calc(100vw - 16px)' } : undefined} side={side} align={align} sideOffset={6} collisionPadding={8}>
          {children}
        </RP.Content>
      </RP.Portal>
    </RP.Root>
  )
}
