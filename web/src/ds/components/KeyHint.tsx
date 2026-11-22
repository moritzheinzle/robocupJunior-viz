import { cx } from '../cx'
import s from './KeyHint.module.css'

export interface KeyHintProps {
  /** Keys, e.g. ['Ctrl', 'K'] or a single 'R'. Rendered as one kbd per key. */
  keys: string | string[]
  /** Use inside inverted surfaces (tooltips, primary buttons). */
  inverted?: boolean
  className?: string
}

export function KeyHint({ keys, inverted, className }: KeyHintProps) {
  const list = Array.isArray(keys) ? keys : [keys]
  return (
    <span className={cx(s.group, className)}>
      {list.map((k, i) => (
        <kbd key={i} className={cx(s.kbd, inverted && s.inverted)}>
          {k}
        </kbd>
      ))}
    </span>
  )
}
