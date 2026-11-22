import * as RS from '@radix-ui/react-slider'
import { cx } from '../cx'
import { NumberField } from './NumberField'
import s from './Slider.module.css'

export interface SliderProps {
  value: number
  /** Fires continuously while dragging. */
  onChange: (v: number) => void
  /** Fires once when the drag (or an edit of the number field) ends. */
  onCommit?: (v: number) => void
  min: number
  max: number
  step?: number
  unit?: string
  disabled?: boolean
  'aria-label'?: string
  className?: string
}

export function Slider({ value, onChange, onCommit, min, max, step = 1, unit, disabled, className, ...rest }: SliderProps) {
  return (
    <div className={cx(s.wrap, className)}>
      <RS.Root
        className={s.root}
        value={[value]}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onValueChange={([v]) => onChange(v)}
        onValueCommit={([v]) => onCommit?.(v)}
      >
        <RS.Track className={s.track}>
          <RS.Range className={s.range} />
        </RS.Track>
        <RS.Thumb className={s.thumb} aria-label={rest['aria-label'] ?? 'value'} />
      </RS.Root>
      <NumberField
        className={s.num}
        size="sm"
        value={value}
        onChange={onChange}
        onCommit={onCommit}
        min={min}
        max={max}
        step={step}
        unit={unit}
        disabled={disabled}
        aria-label={rest['aria-label'] ? `${rest['aria-label']} value` : 'value'}
      />
    </div>
  )
}
