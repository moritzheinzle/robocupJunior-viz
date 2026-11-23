import { ChevronDown, Search, Tag, Trash2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Button, KeyHint, Menu, Segmented, Select, cx, useTheme } from '../../../ds'
import type { DatasetInfo } from '../model'
import { deleteSelection, relabelSelection } from './actions'
import { classColor } from './classColor'
import { classOrder, digitForClass } from './keymap'
import { clearSelection } from './useExploreKeys'
import { useExplore } from './store'
import type { ViewSize } from './gridMath'
import s from './Explore.module.css'

const SIZES: { value: ViewSize; label: string; title: string }[] = [
  { value: 'S', label: 'S', title: 'Small thumbnails' },
  { value: 'M', label: 'M', title: 'Medium thumbnails' },
  { value: 'L', label: 'L', title: 'Large thumbnails' },
]

export interface ToolbarProps {
  datasets: DatasetInfo[]
  onPickDataset: (name: string) => void
}

/** Dataset picker, class chips (with the digit that relabels to them), search, thumbnail size and selection actions. */
export function Toolbar({ datasets, onPickDataset }: ToolbarProps) {
  const theme = useTheme()
  const dataset = useExplore((x) => x.dataset)
  const info = useExplore((x) => x.info)
  const classes = useExplore((x) => x.classes)
  const view = useExplore((x) => x.view)
  const total = useExplore((x) => x.total)
  const selected = useExplore((x) => x.sel.set.size)
  const busy = useExplore((x) => x.busy)
  const order = classOrder(info?.classes)

  // search: typing is local, the applied query (which refetches everything) follows after a pause
  const applied = useExplore((x) => x.q)
  const [text, setText] = useState(applied)
  useEffect(() => setText(applied), [applied])
  useEffect(() => {
    if (text === applied) return
    const t = setTimeout(() => useExplore.getState().setQ(text.trim()), 250)
    return () => clearTimeout(t)
  }, [text, applied])

  const toggleClass = (c: string) => {
    const st = useExplore.getState()
    st.setClasses(st.classes.includes(c) ? st.classes.filter((x) => x !== c) : [...st.classes, c])
  }

  return (
    <div className={s.toolbar} data-testid="explore-toolbar">
      <div className={s.toolRow}>
        <Select
          size="sm"
          aria-label="Dataset"
          className={s.datasetSelect}
          value={dataset ?? ''}
          onChange={onPickDataset}
          placeholder="Choose dataset"
          options={datasets.map((d) => ({ value: d.name, label: `${d.name} (${d.count.toLocaleString()})` }))}
        />
        <label className={s.search}>
          <Search size={13} aria-hidden />
          <input
            aria-label="Search samples"
            placeholder="Search label, file, id"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') useExplore.getState().setQ(text.trim())
            }}
          />
          {text && (
            <button type="button" className={s.clearText} aria-label="Clear search" onClick={() => setText('')}>
              <X size={12} />
            </button>
          )}
        </label>
        <span className={s.matchCount} data-testid="explore-total">
          {total.toLocaleString()} {total === 1 ? 'sample' : 'samples'}
        </span>
        <span className={s.spacer} />
        {selected > 0 && (
          <div className={s.selActions} data-testid="explore-selection-bar">
            <span className={s.selCount} data-testid="explore-selected">
              {selected.toLocaleString()} selected
            </span>
            <Menu
              align="end"
              trigger={<Button size="sm" icon={<Tag />} iconRight={<ChevronDown />} disabled={busy} data-testid="explore-relabel-menu">Relabel</Button>}
              items={order.map((c) => ({ label: c, keys: digitForClass(order, c)?.toString(), onSelect: () => relabelSelection(c) }))}
            />
            <Button size="sm" variant="danger" icon={<Trash2 />} disabled={busy} onClick={deleteSelection} data-testid="explore-delete">
              Delete <KeyHint keys="Del" />
            </Button>
            <Button size="sm" variant="ghost" aria-label="Clear selection" icon={<X />} onClick={clearSelection} />
          </div>
        )}
      </div>
      <div className={s.chipRow} role="group" aria-label="Class filter">
        {order.map((c) => {
          const on = classes.includes(c)
          const d = digitForClass(order, c)
          return (
            <button key={c} type="button" className={cx(s.chip, on && s.chipOn)} aria-pressed={on} data-testid={`class-chip-${c}`} onClick={() => toggleClass(c)}>
              <i className={s.dot} style={{ background: classColor(order, c, theme) }} />
              <span>{c}</span>
              <span className={s.chipCount}>{(info?.classes[c] ?? 0).toLocaleString()}</span>
              {d != null && <KeyHint keys={String(d)} className={s.chipKey} />}
            </button>
          )
        })}
        {classes.length > 0 && (
          <button type="button" className={s.chipClear} onClick={() => useExplore.getState().setClasses([])}>
            Clear filter
          </button>
        )}
        <span className={s.spacer} />
        <Segmented size="sm" aria-label="Thumbnail size" value={view} onChange={(v) => useExplore.getState().setView(v)} options={SIZES} />
      </div>
    </div>
  )
}
