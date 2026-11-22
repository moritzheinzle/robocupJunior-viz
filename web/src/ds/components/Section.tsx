import { ChevronDown } from 'lucide-react'
import { useId, useState, type ComponentProps, type ReactNode } from 'react'
import { cx } from '../cx'
import s from './Section.module.css'

export interface CardProps extends ComponentProps<'div'> {
  /** Remove inner padding (tables, lists). */
  flush?: boolean
}

export function Card({ flush, className, ...rest }: CardProps) {
  return <div className={cx(s.card, flush && s.flush, className)} {...rest} />
}

export interface SectionProps {
  title: string
  collapsible?: boolean
  defaultOpen?: boolean
  /** Right-aligned header content (icon buttons, badges). */
  actions?: ReactNode
  /** Draw as a bordered card instead of a divider-separated inspector section. */
  card?: boolean
  children: ReactNode
  className?: string
}

export function Section({ title, collapsible, defaultOpen = true, actions, card, children, className }: SectionProps) {
  const [open, setOpen] = useState(defaultOpen)
  const bodyId = useId()
  const expanded = !collapsible || open
  return (
    <section className={cx(s.section, card && s.cardSection, className)}>
      <header className={s.header}>
        {collapsible ? (
          <button
            type="button"
            className={s.toggle}
            aria-expanded={open}
            aria-controls={bodyId}
            onClick={() => setOpen((o) => !o)}
          >
            <ChevronDown size={12} className={cx(s.chev, !open && s.closed)} />
            {title}
          </button>
        ) : (
          <h3 className={s.title}>{title}</h3>
        )}
        {actions && <div className={s.actions}>{actions}</div>}
      </header>
      {expanded && (
        <div id={bodyId} className={s.body}>
          {children}
        </div>
      )}
    </section>
  )
}
