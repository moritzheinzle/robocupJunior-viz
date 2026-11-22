import { useMemo } from 'react'
import { cx } from '../../ds'
import { cellMix, confusionCells, type Confusion } from './model'
import s from './Train.module.css'

export interface ConfusionMatrixProps {
  data: Confusion
  /** Makes cells clickable (e.g. to filter the misclassified list). */
  onCell?: (trueClass: string, predClass: string) => void
  /** Highlight this (true, pred) pair. */
  active?: { trueClass: string; predClass: string } | null
}

/**
 * Confusion matrix as a CSS grid. Intensity is the share of the true class (row-normalised), drawn as a mix of the text
 * and background tokens, so it is a pure gray ramp that follows light and dark. Mistakes (off-diagonal, count > 0) get
 * an outline so they stand out without any hue.
 */
export function ConfusionMatrix({ data, onCell, active }: ConfusionMatrixProps) {
  const cells = useMemo(() => confusionCells(data.matrix), [data.matrix])
  const n = data.classes.length
  return (
    <div className={s.cmWrap}>
      <div className={s.cmAxis}>Predicted</div>
      <div className={s.cm} style={{ gridTemplateColumns: `max-content repeat(${n}, minmax(26px, 1fr))` }} role="table" aria-label="Confusion matrix" data-testid="confusion">
        <div className={s.cmCorner} />
        {data.classes.map((c) => (
          <div key={c} className={s.cmColHead} role="columnheader" title={c}>
            <span>{c}</span>
          </div>
        ))}
        {data.classes.map((c, i) => (
          <div key={c} className={s.cmRow} role="row">
            <div className={s.cmRowHead} role="rowheader" title={c}>
              {c}
            </div>
            {cells.slice(i * n, i * n + n).map((cell) => {
              const pred = data.classes[cell.col]
              const err = !cell.diagonal && cell.count > 0
              const sel = active?.trueClass === c && active.predClass === pred
              const style = { background: `color-mix(in srgb, var(--text) ${cellMix(cell.frac)}%, var(--bg))`, color: cell.frac > 0.5 ? 'var(--bg)' : 'var(--text)' }
              const label = `${c} predicted as ${pred}: ${cell.count} (${Math.round(cell.frac * 100)}%)`
              const cls = cx(s.cmCell, err && s.cmErr, sel && s.cmSel, cell.count === 0 && s.cmZero)
              return onCell && err ? (
                <button key={cell.col} type="button" role="cell" className={cls} style={style} title={label} aria-label={label} onClick={() => onCell(c, pred)}>
                  {cell.count}
                </button>
              ) : (
                <div key={cell.col} role="cell" className={cls} style={style} title={label} aria-label={label}>
                  {cell.count === 0 ? '·' : cell.count}
                </div>
              )
            })}
          </div>
        ))}
      </div>
      <div className={s.cmLegend} aria-hidden>
        <span>0%</span>
        <span className={s.cmRamp} />
        <span>100% of true class</span>
        <span className={s.cmKeyErr}>mistake</span>
      </div>
    </div>
  )
}
