import { useVirtualizer } from '@tanstack/react-virtual'
import { ArrowUp, Gauge, GitBranch, GitCompareArrows, Search, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { Link, useSearch } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Badge, Button, cx, EmptyState, KeyHint, Select, Spinner } from '../../ds'
import { useHotkey } from '../../lib/hotkeys'
import { formatDuration } from '../../lib/format'
import { toast } from '../../ds'
import { useRunsPage } from './api'
import { KindBadge, StatusMark } from './parts'
import { compareHref, filtersActive, filtersToSearch, formatWhen, mergePages, MAX_COMPARE, NO_FILTERS, parseFilters, splitNew, STATUSES, summaryDigest, type Anchor, type RunFilters, type RunItem } from './model'
import { useRunsUi } from './store'
import s from './Runs.module.css'

const ROW = 34
const HEAD = 30
const ALL = '__all'
const SEARCH_DEBOUNCE_MS = 250

/** Reflect filters in the URL (replace, so typing does not fill the history). */
const go = (f: RunFilters) => navigate(`/runs${filtersToSearch(f)}`, { replace: true })

function SearchBox({ value, onCommit }: { value: string; onCommit: (q: string) => void }) {
  const [text, setText] = useState(value)
  const committed = useRef(value)
  // the URL changed from outside (back button, cleared filters)
  useEffect(() => {
    if (value !== committed.current) {
      committed.current = value
      setText(value)
    }
  }, [value])
  useEffect(() => {
    if (text === committed.current) return
    const t = setTimeout(() => {
      committed.current = text
      onCommit(text)
    }, SEARCH_DEBOUNCE_MS)
    return () => clearTimeout(t)
  }, [text, onCommit])
  return (
    <label className={s.search}>
      <Search size={13} aria-hidden />
      <input
        id="runs-search"
        className={s.searchInput}
        aria-label="Search runs"
        placeholder="Search id, name, notes, tags"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            if (text) setText('')
            else (e.target as HTMLElement).blur()
            e.stopPropagation()
          } else if (e.key === 'Enter' || e.key === 'ArrowDown') {
            ;(e.target as HTMLElement).blur()
            document.getElementById('runs-list')?.focus()
          }
        }}
      />
      {text ? (
        <button type="button" className={s.searchClear} aria-label="Clear search" onClick={() => setText('')}>
          <X size={12} />
        </button>
      ) : (
        <KeyHint keys="/" />
      )}
    </label>
  )
}

const opt = (all: string, values: string[]) => [{ value: ALL, label: all }, ...values.map((v) => ({ value: v, label: v }))]

export function RunsList() {
  const search = useSearch()
  const filters = useMemo(() => parseFilters(search), [search])
  const ui = useRunsUi()
  const query = useRunsPage(filters)
  const all = useMemo(() => mergePages(query.data?.pages ?? []), [query.data])
  const total = query.data?.pages[0]?.total ?? 0

  useEffect(() => ui.setListSearch(search ? `?${search}` : ''), [search]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    ui.learn(all.map((r) => r.kind), all.flatMap((r) => r.tags))
  }, [all]) // eslint-disable-line react-hooks/exhaustive-deps

  // Rows that arrive while the user is scrolled away wait behind a "N new" button, so nothing moves under the cursor.
  const [anchor, setAnchor] = useState<Anchor | null>(null)
  const headRef = useRef<Anchor | null>(null)
  headRef.current = all[0] ? { created: all[0].created, id: all[0].id } : null
  const { shown, fresh } = useMemo(() => splitNew(all, anchor), [all, anchor])
  const filterKey = JSON.stringify(filters)
  useEffect(() => setAnchor(null), [filterKey])

  const scroller = useRef<HTMLDivElement>(null)
  const virt = useVirtualizer({ count: shown.length + (query.hasNextPage ? 1 : 0), getScrollElement: () => scroller.current, estimateSize: () => ROW, overscan: 14, scrollMargin: HEAD })
  const onScroll = useCallback(() => {
    const top = scroller.current?.scrollTop ?? 0
    setAnchor((a) => (top > ROW * 1.5 ? (a ?? headRef.current) : top < ROW * 0.5 ? null : a))
  }, [])

  const items = virt.getVirtualItems()
  const lastIdx = items.length ? items[items.length - 1].index : -1
  useEffect(() => {
    if (lastIdx >= shown.length - 12 && query.hasNextPage && !query.isFetchingNextPage) void query.fetchNextPage()
  }, [lastIdx, shown.length, query.hasNextPage, query.isFetchingNextPage]) // eslint-disable-line react-hooks/exhaustive-deps

  const [activeId, setActiveId] = useState<string | null>(null)
  const activeIdx = Math.max(0, shown.findIndex((r) => r.id === activeId))
  const move = (to: number) => {
    const i = Math.max(0, Math.min(shown.length - 1, to))
    if (shown[i]) {
      setActiveId(shown[i].id)
      virt.scrollToIndex(i, { align: 'auto' })
    }
  }
  const toggle = (id: string) => {
    if (!ui.toggle(id)) toast(`Compare is limited to ${MAX_COMPARE} runs`)
  }
  const open = (r: RunItem) => navigate(`/runs/${encodeURIComponent(r.id)}`)
  const onKey = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return
    const cur = shown[activeIdx]
    if (e.key === 'ArrowDown' || e.key === 'j') move(activeIdx + 1)
    else if (e.key === 'ArrowUp' || e.key === 'k') move(activeIdx - 1)
    else if (e.key === 'PageDown') move(activeIdx + 10)
    else if (e.key === 'PageUp') move(activeIdx - 10)
    else if (e.key === 'Home') move(0)
    else if (e.key === 'End') move(shown.length - 1)
    else if (e.key === 'Enter' && cur) open(cur)
    else if ((e.key === ' ' || e.key === 'x') && cur) toggle(cur.id)
    else return
    e.preventDefault()
  }

  const canCompare = ui.selected.length >= 2
  const compare = () => canCompare && navigate(compareHref({ ids: ui.selected }))
  useHotkey({ id: 'runs.search', combo: '/', scope: 'section:runs', description: 'Search runs', when: () => location.pathname === '/runs', run: () => document.getElementById('runs-search')?.focus() })
  useHotkey({ id: 'runs.compare', combo: 'c', scope: 'section:runs', description: 'Compare ticked runs', when: () => location.pathname === '/runs' && useRunsUi.getState().selected.length >= 2, run: compare })
  useHotkey({ id: 'runs.clear', combo: 'Escape', scope: 'section:runs', description: 'Clear ticked runs', when: () => location.pathname === '/runs' && useRunsUi.getState().selected.length > 0, run: () => ui.setSelected([]) })

  const set = (patch: Partial<RunFilters>) => go({ ...filters, ...patch })
  const onQ = useCallback((q: string) => go({ ...parseFilters(location.search), q }), [])
  const active = filtersActive(filters)
  const scrollTop = () => scroller.current?.scrollTo({ top: 0 })

  return (
    <div className={s.screen} data-testid="runs-list">
      <div className={s.toolbar}>
        <SearchBox value={filters.q} onCommit={onQ} />
        <Select size="sm" aria-label="Kind" value={filters.kind || ALL} onChange={(v) => set({ kind: v === ALL ? '' : v })} options={opt('All kinds', [...new Set([...ui.kinds, filters.kind].filter(Boolean))])} />
        <Select size="sm" aria-label="Status" value={filters.status || ALL} onChange={(v) => set({ status: v === ALL ? '' : v })} options={opt('Any status', STATUSES)} />
        <Select size="sm" aria-label="Tag" value={filters.tag || ALL} onChange={(v) => set({ tag: v === ALL ? '' : v })} options={opt('Any tag', [...new Set([...ui.tags, filters.tag].filter(Boolean))])} />
        {active && (
          <Button size="sm" variant="ghost" icon={<X />} onClick={() => go(NO_FILTERS)}>
            Clear filters
          </Button>
        )}
        <span className={s.grow} />
        <span className={s.count} data-testid="runs-count" aria-live="polite">
          {query.isPending ? 'Loading' : `${Math.max(0, total - fresh)} run${total - fresh === 1 ? '' : 's'}`}
        </span>
        {ui.selected.length > 0 && (
          <Button size="sm" variant="ghost" onClick={() => ui.setSelected([])}>
            Clear {ui.selected.length}
          </Button>
        )}
        <Button size="sm" icon={<Gauge />} onClick={() => navigate('/runs/benchmark')} data-testid="runs-benchmark">
          Benchmark
        </Button>
        <Button size="sm" variant="primary" icon={<GitCompareArrows />} disabled={!canCompare} onClick={compare} data-testid="runs-compare" title={canCompare ? 'Compare the ticked runs' : `Tick 2 to ${MAX_COMPARE} runs to compare`}>
          Compare{ui.selected.length ? ` (${ui.selected.length})` : ''}
        </Button>
      </div>

      <div className={s.table} role="grid" aria-label="Runs" aria-rowcount={total}>
        <div
          id="runs-list"
          ref={scroller}
          className={s.scroll}
          tabIndex={0}
          onScroll={onScroll}
          onKeyDown={onKey}
          aria-label="Runs list"
          aria-activedescendant={shown[activeIdx] ? `run-row-${shown[activeIdx].id}` : undefined}
        >
          <div className={cx(s.row, s.headRow)} role="row">
            <span role="columnheader" aria-label="Select" />
            <span role="columnheader">Status</span>
            <span role="columnheader">Kind</span>
            <span role="columnheader">Name</span>
            <span role="columnheader">Tags</span>
            <span role="columnheader">Summary</span>
            <span role="columnheader" className={s.right}>Started</span>
            <span role="columnheader" className={s.right}>Took</span>
          </div>
          {fresh > 0 && (
            <div className={s.freshWrap}>
              <button type="button" className={s.fresh} data-testid="runs-fresh" onClick={scrollTop}>
                <ArrowUp size={12} /> {fresh} new run{fresh === 1 ? '' : 's'}
              </button>
            </div>
          )}
          <div style={{ height: virt.getTotalSize(), position: 'relative' }}>
            {items.map((v) => {
              const r = shown[v.index]
              const pos = { transform: `translateY(${v.start - HEAD}px)`, height: ROW }
              if (!r)
                return (
                  <div key="more" className={s.more} style={pos}>
                    <Spinner size={12} /> Loading more
                  </div>
                )
              const picked = ui.selected.indexOf(r.id)
              const digest = summaryDigest(r.summary)
              return (
                <div
                  key={r.id}
                  id={`run-row-${r.id}`}
                  role="row"
                  aria-selected={picked >= 0}
                  data-testid="run-row"
                  data-id={r.id}
                  className={cx(s.row, s.bodyRow, picked >= 0 && s.picked, shown[activeIdx]?.id === r.id && s.activeRow)}
                  style={pos}
                  onClick={() => open(r)}
                  onMouseMove={() => activeId !== r.id && setActiveId(r.id)}
                >
                  <span role="gridcell" onClick={(e) => e.stopPropagation()}>
                    <input
                      type="checkbox"
                      className={s.check}
                      aria-label={`Select ${r.name || r.id} for compare`}
                      checked={picked >= 0}
                      disabled={picked < 0 && ui.selected.length >= MAX_COMPARE}
                      onChange={() => toggle(r.id)}
                    />
                  </span>
                  <span role="gridcell">
                    <StatusMark status={r.status} />
                  </span>
                  <span role="gridcell">
                    <KindBadge kind={r.kind} />
                  </span>
                  <span role="gridcell" className={s.nameCell}>
                    <Link href={`/runs/${encodeURIComponent(r.id)}`} className={s.nameLink} onClick={(e) => e.stopPropagation()} title={r.id}>
                      {r.name || r.id}
                    </Link>
                    {r.parents.length > 0 && <span className={s.dim} title={`${r.parents.length} parent run(s)`}><GitBranch size={11} aria-label="has parents" /> {r.parents.length}</span>}
                  </span>
                  <span role="gridcell" className={s.tags}>
                    {r.tags.slice(0, 3).map((t) => (
                      <button key={t} type="button" className={s.tag} onClick={(e) => { e.stopPropagation(); set({ tag: t }) }} title={`Filter by tag ${t}`}>
                        {t}
                      </button>
                    ))}
                    {r.tags.length > 3 && <span className={s.dim}>+{r.tags.length - 3}</span>}
                  </span>
                  <span role="gridcell" className={s.digest}>
                    {digest.map((d) => (
                      <span key={d.key} className={s.kv}>
                        <span className={s.dim}>{d.key}</span> {d.value}
                      </span>
                    ))}
                  </span>
                  <span role="gridcell" className={cx(s.right, s.num)}>{formatWhen(r.created)}</span>
                  <span role="gridcell" className={cx(s.right, s.num)}>{r.ended != null ? formatDuration(r.ended - r.created) : r.status === 'running' ? '…' : '–'}</span>
                </div>
              )
            })}
          </div>
          {!query.isPending && shown.length === 0 && (
            <EmptyState
              title={active ? 'No runs match these filters' : 'No runs yet'}
              description={active ? 'Loosen the filters or clear them.' : 'Training, dataset, eval and evolve jobs record their runs here.'}
              action={active ? <Button size="sm" onClick={() => go(NO_FILTERS)}>Clear filters</Button> : undefined}
            />
          )}
          {query.isError && shown.length === 0 && <EmptyState title="Could not load runs" description={(query.error as Error).message} action={<Button size="sm" onClick={() => void query.refetch()}>Retry</Button>} />}
        </div>
      </div>
      <div className={s.footer}>
        <span><KeyHint keys="↑" /> <KeyHint keys="↓" /> move</span>
        <span><KeyHint keys="Space" /> tick</span>
        <span><KeyHint keys="Enter" /> open</span>
        <span><KeyHint keys="C" /> compare</span>
        {ui.selected.length > 0 && <Badge variant="outline">{ui.selected.length} of {MAX_COMPARE} ticked</Badge>}
      </div>
    </div>
  )
}
