import { useQuery } from '@tanstack/react-query'
import { Maximize2, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'wouter'
import { api } from '../../../api/client'
import { Button, KeyHint, PropRow, Section, Select, useTheme } from '../../../ds'
import { deleteSelection, ensureRows, relabelSelection, resolve } from './actions'
import type { SampleRow, Scope } from './caches'
import { classColor } from './classColor'
import { classOrder, digitForClass } from './keymap'
import { ATLAS_PAGE, pageOf } from './gridMath'
import { selectedList } from './selection'
import { classesKey, useExplore } from './store'
import { openLarge } from './useExploreKeys'
import { ZoomImage } from './ZoomImage'
import s from './Explore.module.css'

export const sampleImageUrl = (name: string, id: number, rev: string): string => `/api/datasets/${encodeURIComponent(name)}/samples/${id}/image?v=${encodeURIComponent(rev)}`

/** Metadata row of the sample at filtered position `pos` (loads its page on demand). */
export function useSampleRow(scope: Scope | null, pos: number | null): SampleRow | null {
  const [row, setRow] = useState<SampleRow | null>(null)
  const key = scope ? `${scope.name}|${scope.rev}|${scope.classes}|${scope.q}|${pos}` : ''
  useEffect(() => {
    setRow(null)
    if (!scope || pos == null) return
    let live = true
    ensureRows(scope, pageOf(pos))
      .then((rows) => live && setRow(rows[pos - pageOf(pos) * ATLAS_PAGE] ?? null))
      .catch(() => undefined)
    return () => {
      live = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return row
}

const fmtBytes = (b: number): string => (b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} kB`)

function cellValue(v: unknown): string {
  if (v == null) return ''
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(3).replace(/0+$/, '').replace(/\.$/, '')
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}

function MetaTable({ row }: { row: SampleRow }) {
  const entries = Object.entries(row.meta).filter(([k]) => k !== 'label')
  return (
    <dl className={s.meta} data-testid="explore-meta">
      <dt>id</dt>
      <dd>{row.id}</dd>
      {entries.map(([k, v]) => (
        <div key={k} className={s.metaRow}>
          <dt>{k}</dt>
          <dd title={cellValue(v)}>{cellValue(v)}</dd>
        </div>
      ))}
    </dl>
  )
}

function useSourceRun(name: string | null) {
  return useQuery({
    queryKey: ['runs', 'dataset-source', name],
    enabled: !!name,
    staleTime: 30_000,
    queryFn: async () => {
      const { data } = await api.GET('/api/runs', { params: { query: { kind: 'dataset' } } })
      return (data ?? []).filter((r) => r.name === name).sort((a, b) => b.created - a.created)[0] ?? null
    },
  })
}

/** Nothing selected: the class distribution (click a bar to filter) and the dataset facts. */
function DatasetOverview() {
  const theme = useTheme()
  const info = useExplore((x) => x.info)
  const classes = useExplore((x) => x.classes)
  const { data: run } = useSourceRun(info?.name ?? null)
  if (!info) return null
  const order = classOrder(info.classes)
  const max = Math.max(1, ...Object.values(info.classes))
  const toggle = (c: string) => {
    const st = useExplore.getState()
    st.setClasses(st.classes.includes(c) ? st.classes.filter((x) => x !== c) : [...st.classes, c])
  }
  return (
    <>
      <Section title="Class distribution">
        <ul className={s.bars} data-testid="explore-distribution">
          {order.map((c) => {
            const n = info.classes[c] ?? 0
            const dim = classes.length > 0 && !classes.includes(c)
            return (
              <li key={c}>
                <button type="button" className={s.bar} data-dim={dim || undefined} aria-label={`Filter ${c}`} onClick={() => toggle(c)}>
                  <span className={s.barLabel}>
                    {digitForClass(order, c) != null && <KeyHint keys={String(digitForClass(order, c))} />}
                    {c}
                  </span>
                  <span className={s.barTrack}>
                    <span className={s.barFill} style={{ width: `${(n / max) * 100}%`, background: classColor(order, c, theme) }} />
                  </span>
                  <span className={s.barValue}>{n.toLocaleString()}</span>
                </button>
              </li>
            )
          })}
        </ul>
      </Section>
      <Section title="Dataset">
        <PropRow label="Samples">
          <span className={s.value}>{info.count.toLocaleString()}</span>
        </PropRow>
        <PropRow label="Image size">
          <span className={s.value}>{info.size ? `${info.size[1]} x ${info.size[0]} px` : 'unknown'}</span>
        </PropRow>
        <PropRow label="Revision">
          <span className={s.value} title={info.rev} data-testid="explore-rev">
            {info.rev.slice(0, 10)}
          </span>
        </PropRow>
        <PropRow label="On disk">
          <span className={s.value}>{fmtBytes(info.bytes)}</span>
        </PropRow>
        <PropRow label="Updated">
          <span className={s.value}>{new Date(info.modified * 1000).toLocaleString()}</span>
        </PropRow>
        {run && (
          <PropRow label="Source run">
            <Link href={`/runs/${run.id}`} className={s.link}>
              {run.id}
            </Link>
          </PropRow>
        )}
      </Section>
    </>
  )
}

function RelabelSelect({ value, order, placeholder }: { value: string; order: string[]; placeholder: string }) {
  return (
    <Select
      size="sm"
      aria-label="Relabel to"
      className={s.fullWidth}
      value={value}
      placeholder={placeholder}
      onChange={(v) => relabelSelection(v)}
      options={order.map((c) => ({ value: c, label: digitForClass(order, c) != null ? `${digitForClass(order, c)}  ${c}` : c }))}
    />
  )
}

function SingleInspector({ pos, scope, order }: { pos: number; scope: Scope; order: string[] }) {
  const theme = useTheme()
  const row = useSampleRow(scope, pos)
  return (
    <>
      <Section title="Sample" actions={<Button size="sm" variant="ghost" icon={<Maximize2 />} aria-label="Open large view" onClick={() => openLarge(pos)} />}>
        {row ? <ZoomImage key={row.id} src={sampleImageUrl(scope.name, row.id, scope.rev)} alt={`Sample ${row.id}, ${row.label}`} testId="explore-preview" /> : <div className={s.previewPh} />}
      </Section>
      <Section title="Label">
        <RelabelSelect value={row?.label ?? ''} order={order} placeholder="Relabel to…" />
        {row && (
          <div className={s.labelNote}>
            <i className={s.dot} style={{ background: classColor(order, row.label, theme) }} />
            {row.label}
          </div>
        )}
      </Section>
      {row && (
        <Section title="Metadata">
          <MetaTable row={row} />
        </Section>
      )}
      <Section title="Actions">
        <Button size="sm" variant="danger" icon={<Trash2 />} onClick={deleteSelection} data-testid="explore-delete-inspector">
          Delete sample <KeyHint keys="Del" />
        </Button>
      </Section>
    </>
  )
}

function MultiInspector({ scope, order }: { scope: Scope; order: string[] }) {
  const theme = useTheme()
  const sel = useExplore((x) => x.sel)
  const [counts, setCounts] = useState<Record<string, number> | null>(null)
  useEffect(() => {
    setCounts(null)
    let live = true
    const t = setTimeout(() => {
      resolve(scope, selectedList(sel))
        .then(({ labels }) => {
          if (!live) return
          const c: Record<string, number> = {}
          for (const l of labels) c[l] = (c[l] ?? 0) + 1
          setCounts(c)
        })
        .catch(() => undefined)
    }, 150)
    return () => {
      live = false
      clearTimeout(t)
    }
  }, [sel, scope])
  const max = useMemo(() => Math.max(1, ...Object.values(counts ?? {})), [counts])
  return (
    <>
      <Section title={`${sel.set.size.toLocaleString()} samples selected`}>
        <ul className={s.bars} data-testid="explore-selection-summary">
          {counts == null && <li className={s.muted}>Counting…</li>}
          {counts &&
            order
              .filter((c) => counts[c])
              .map((c) => (
                <li key={c} className={s.barStatic}>
                  <span className={s.barLabel}>{c}</span>
                  <span className={s.barTrack}>
                    <span className={s.barFill} style={{ width: `${(counts[c] / max) * 100}%`, background: classColor(order, c, theme) }} />
                  </span>
                  <span className={s.barValue}>{counts[c]}</span>
                </li>
              ))}
        </ul>
      </Section>
      <Section title="Relabel all">
        <RelabelSelect value="" order={order} placeholder="Relabel to…" />
      </Section>
      <Section title="Actions">
        <Button size="sm" variant="danger" icon={<Trash2 />} onClick={deleteSelection}>
          Delete {sel.set.size.toLocaleString()} <KeyHint keys="Del" />
        </Button>
      </Section>
    </>
  )
}

/** Right panel (320 px, `]`): dataset overview, one sample, or a multi-selection. */
export function ExploreInspector() {
  const dataset = useExplore((x) => x.dataset)
  const info = useExplore((x) => x.info)
  const classes = useExplore((x) => x.classes)
  const q = useExplore((x) => x.q)
  const sel = useExplore((x) => x.sel)
  const scope = useMemo<Scope | null>(() => (dataset && info ? { name: dataset, rev: info.rev, classes: classesKey(classes), q } : null), [dataset, info, classes, q])
  const order = classOrder(info?.classes)
  return (
    <aside className={s.inspector} data-testid="explore-inspector" aria-label="Inspector">
      {!scope || sel.set.size === 0 ? <DatasetOverview /> : sel.set.size === 1 ? <SingleInspector pos={selectedList(sel)[0]} scope={scope} order={order} /> : <MultiInspector scope={scope} order={order} />}
    </aside>
  )
}
