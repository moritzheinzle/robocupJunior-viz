import { ArrowDown, ArrowUp, ChevronsUpDown } from 'lucide-react'
import { useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { cx } from '../cx'
import s from './Table.module.css'

export interface Column<T> {
  key: string
  header: ReactNode
  cell: (row: T) => ReactNode
  /** Makes the column sortable. */
  sortValue?: (row: T) => string | number
  align?: 'left' | 'right'
  width?: number | string
  mono?: boolean
}

export interface TableProps<T> {
  columns: Column<T>[]
  rows: T[]
  rowKey: (row: T) => string
  selectedKey?: string | null
  /** Makes rows selectable (click, Enter, Space). */
  onSelect?: (key: string, row: T) => void
  /** Scroll container height; the header stays sticky. */
  maxHeight?: number | string
  empty?: ReactNode
  'aria-label'?: string
  className?: string
}

type Sort = { key: string; dir: 'asc' | 'desc' } | null

export function Table<T>({
  columns,
  rows,
  rowKey,
  selectedKey,
  onSelect,
  maxHeight,
  empty,
  className,
  ...rest
}: TableProps<T>) {
  const [sort, setSort] = useState<Sort>(null)
  const [active, setActive] = useState(0)
  const bodyRef = useRef<HTMLTableSectionElement>(null)

  const sorted = useMemo(() => {
    if (!sort) return rows
    const col = columns.find((c) => c.key === sort.key)
    if (!col?.sortValue) return rows
    const f = col.sortValue
    const m = sort.dir === 'asc' ? 1 : -1
    return [...rows].sort((a, b) => {
      const x = f(a)
      const y = f(b)
      return (x < y ? -1 : x > y ? 1 : 0) * m
    })
  }, [rows, sort, columns])

  const cycle = (key: string) =>
    setSort((cur) =>
      cur?.key !== key ? { key, dir: 'asc' } : cur.dir === 'asc' ? { key, dir: 'desc' } : null,
    )

  const focusRow = (i: number) => {
    const n = Math.max(0, Math.min(sorted.length - 1, i))
    setActive(n)
    ;(bodyRef.current?.children[n] as HTMLElement | undefined)?.focus()
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTableSectionElement>) => {
    const i = Math.min(active, sorted.length - 1)
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      focusRow(i + 1)
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      focusRow(i - 1)
    } else if (e.key === 'Home') {
      e.preventDefault()
      focusRow(0)
    } else if (e.key === 'End') {
      e.preventDefault()
      focusRow(sorted.length - 1)
    } else if ((e.key === 'Enter' || e.key === ' ') && onSelect && sorted[i]) {
      e.preventDefault()
      onSelect(rowKey(sorted[i]), sorted[i])
    }
  }

  return (
    <div className={cx(s.wrap, className)} style={{ maxHeight }}>
      <table className={s.table} role="grid" aria-label={rest['aria-label']}>
        <thead className={s.head}>
          <tr>
            {columns.map((c) => {
              const dir = sort?.key === c.key ? sort.dir : null
              return (
                <th
                  key={c.key}
                  scope="col"
                  className={cx(s.th, c.align === 'right' && s.right)}
                  style={{ width: c.width }}
                  aria-sort={dir ? (dir === 'asc' ? 'ascending' : 'descending') : c.sortValue ? 'none' : undefined}
                >
                  {c.sortValue ? (
                    <button type="button" className={s.sortBtn} onClick={() => cycle(c.key)}>
                      {c.header}
                      {dir === 'asc' ? <ArrowUp size={11} /> : dir === 'desc' ? <ArrowDown size={11} /> : <ChevronsUpDown size={11} className={s.idle} />}
                    </button>
                  ) : (
                    c.header
                  )}
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody ref={bodyRef} onKeyDown={onKeyDown}>
          {sorted.map((row, i) => {
            const k = rowKey(row)
            const selected = selectedKey === k
            return (
              <tr
                key={k}
                tabIndex={i === Math.min(active, sorted.length - 1) ? 0 : -1}
                aria-selected={onSelect ? selected : undefined}
                className={cx(s.tr, onSelect && s.selectable, selected && s.selected)}
                onFocus={() => setActive(i)}
                onClick={() => onSelect?.(k, row)}
              >
                {columns.map((c) => (
                  <td key={c.key} className={cx(s.td, c.align === 'right' && s.right, c.mono && s.mono)}>
                    {c.cell(row)}
                  </td>
                ))}
              </tr>
            )
          })}
        </tbody>
      </table>
      {sorted.length === 0 && empty && <div className={s.empty}>{empty}</div>}
    </div>
  )
}
