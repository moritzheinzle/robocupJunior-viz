import * as RD from '@radix-ui/react-dialog'
import { X } from 'lucide-react'
import type { ReactNode } from 'react'
import { useScope } from '../../lib/hotkeys'
import { Button } from './Button'
import s from './Dialog.module.css'

export interface DialogProps {
  open: boolean
  onOpenChange: (o: boolean) => void
  title: string
  description?: ReactNode
  children?: ReactNode
  /** Footer buttons. */
  footer?: ReactNode
  width?: number
}

export function Dialog({ open, onOpenChange, title, description, children, footer, width = 440 }: DialogProps) {
  useScope('dialog', open) // section hotkeys must not act behind an open dialog
  return (
    <RD.Root open={open} onOpenChange={onOpenChange}>
      <RD.Portal>
        <RD.Overlay className={s.overlay} />
        <RD.Content className={s.content} style={{ width }}>
          <div className={s.header}>
            <RD.Title className={s.title}>{title}</RD.Title>
            <RD.Close className={s.close} aria-label="Close">
              <X size={14} />
            </RD.Close>
          </div>
          {description ? (
            <RD.Description className={s.desc}>{description}</RD.Description>
          ) : (
            <RD.Description className={s.sr}>{title}</RD.Description>
          )}
          {children && <div className={s.body}>{children}</div>}
          {footer && <div className={s.footer}>{footer}</div>}
        </RD.Content>
      </RD.Portal>
    </RD.Root>
  )
}

export interface ConfirmDialogProps {
  open: boolean
  onOpenChange: (o: boolean) => void
  title: string
  description?: ReactNode
  confirmLabel?: string
  cancelLabel?: string
  /** Destructive actions (delete, power off) use the danger button. */
  destructive?: boolean
  onConfirm: () => void
}

export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  destructive,
  onConfirm,
}: ConfirmDialogProps) {
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={title}
      description={description}
      width={400}
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>{cancelLabel}</Button>
          <Button
            variant={destructive ? 'danger' : 'primary'}
            onClick={() => {
              onConfirm()
              onOpenChange(false)
            }}
          >
            {confirmLabel}
          </Button>
        </>
      }
    />
  )
}
