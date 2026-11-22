import * as RT from '@radix-ui/react-tooltip'
import type { ReactElement, ReactNode } from 'react'
import s from './Tooltip.module.css'

export interface TooltipProps {
  content: ReactNode
  children: ReactElement
  side?: 'top' | 'right' | 'bottom' | 'left'
  delay?: number
}

export function Tooltip({ content, children, side = 'top', delay = 350 }: TooltipProps) {
  return (
    <RT.Provider delayDuration={delay} skipDelayDuration={150}>
      <RT.Root>
        <RT.Trigger asChild>{children}</RT.Trigger>
        <RT.Portal>
          <RT.Content className={s.content} side={side} sideOffset={6}>
            {content}
          </RT.Content>
        </RT.Portal>
      </RT.Root>
    </RT.Provider>
  )
}
