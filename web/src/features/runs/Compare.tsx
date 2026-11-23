import { ArrowLeft, Search, TriangleAlert, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useSearch } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Badge, Button, cx, EmptyState, Select, Spinner, Switch } from '../../ds'
import { useHotkey } from '../../lib/hotkeys'
import { ApiError, useCompare } from './api'
import { compareCharts, filterDiff, kindsOf, RUN_STYLES } from './metrics'
import { compareHref, formatScalar, formatWhen, parseCompare, type CompareResult, type ConfigDiffEntry } from './model'
import { StatusMark } from './parts'
import { PlotChart, Swatch } from './PlotChart'
import { useRunsUi } from './store'
import s from './Runs.module.css'

const AUTO = '__auto'
const X_OPTIONS = ['epoch', 'generation', 'step', 't', 'index']
const CAP = 12

function ConfigDiff({ res, ids, all, onAll }: { res: CompareResult; ids: string[]; all: boolean; onAll: (v: boolean) => void }) {
  const [q, setQ] = useState('')
  const rows = useMemo(() => filterDiff(res.config_diff, !all, q), [res.config_diff, all, q])
  const differing = res.config_diff.filter((e) => !e.equal).length
  return (
    <div data-testid="config-diff">
      <div className={s.metricBar}>
        <Switch checked={!all} onChange={(v) => onAll(!v)} label="Only differences" aria-label="Only differences" />
        <span className={s.dim}>{differing} of {res.config_diff.length} settings differ</span>
        <label className={cx(s.search, s.searchSm)}>
          <Search size={12} aria-hidden />
          <input className={s.searchInput} aria-label="Filter settings" placeholder="Filter settings" value={q} onChange={(e) => setQ(e.target.value)} />
        </label>
      </div>
      <div className={s.diff} role="table" aria-label="Config differences" style={{ ['--cols' as string]: ids.length }}>
        <div className={cx(s.diffRow, s.diffHead)} role="row">
          <span role="columnheader">Setting</span>
          {ids.map((id, i) => (
            <span key={id} role="columnheader" className={s.diffRun}>
              <Swatch style={RUN_STYLES[i]} />
              {res.runs.find((r) => r.id === id)?.name || id}
            </span>
          ))}
        </div>
        {rows.map((e) => (
          <DiffRow key={e.path} e={e} ids={ids} />
        ))}
        {rows.length === 0 && <p className={s.dim} style={{ padding: 'var(--space-3)' }}>{res.config_diff.length === 0 ? 'None of these runs has a config.' : all || q ? 'No setting matches.' : 'The configs are identical.'}</p>}
      </div>
    </div>
  )
}

function DiffRow({ e, ids }: { e: ConfigDiffEntry; ids: string[] }) {
  return (
    <div className={cx(s.diffRow, !e.equal && s.differs)} role="row" data-differs={e.equal ? '0' : '1'} data-testid="diff-row">
      <span role="cell" className={s.diffPath} title={e.path}>{e.path}</span>
      {ids.map((id) => (
        <span key={id} role="cell" className={cx(s.diffVal, !e.present[id] && s.absent)}>
          {e.present[id] ? formatScalar(e.values[id]) : 'absent'}
        </span>
      ))}
    </div>
  )
}

function SummaryTable({ res, ids }: { res: CompareResult; ids: string[] }) {
  const keys = [...new Set(res.runs.flatMap((r) => Object.entries(r.summary).filter(([, v]) => typeof v !== 'object' || v === null).map(([k]) => k)))]
  if (!keys.length) return <p className={s.dim}>No scalar summary values.</p>
  return (
    <div className={s.diff} role="table" aria-label="Summary" style={{ ['--cols' as string]: ids.length }}>
      <div className={cx(s.diffRow, s.diffHead)} role="row">
        <span role="columnheader">Summary</span>
        {ids.map((id, i) => (
          <span key={id} role="columnheader" className={s.diffRun}><Swatch style={RUN_STYLES[i]} />{res.runs.find((r) => r.id === id)?.name || id}</span>
        ))}
      </div>
      {keys.map((k) => (
        <div key={k} className={s.diffRow} role="row">
          <span role="cell" className={s.diffPath}>{k}</span>
          {ids.map((id) => {
            const v = res.runs.find((r) => r.id === id)?.summary[k]
            return <span key={id} role="cell" className={cx(s.diffVal, v === undefined && s.absent)}>{v === undefined ? 'absent' : formatScalar(v)}</span>
          })}
        </div>
      ))}
    </div>
  )
}

export function Compare() {
  const search = useSearch()
  const params = useMemo(() => parseCompare(search), [search])
  const { ids } = params
  const back = useRunsUi((x) => x.listSearch)
  const q = useCompare(ids, params.event, params.x)
  const res = q.data
  const [showAll, setShowAll] = useState(false)
  const href = (patch: Partial<typeof params>) => navigate(compareHref({ ...params, ...patch }), { replace: true })
  const mapped = useMemo(() => (res ? compareCharts(res, ids) : null), [res, ids])
  useHotkey({ id: 'runs.compare.diff', combo: 'd', scope: 'section:runs', description: 'Toggle only differences', when: () => location.pathname === '/runs/compare', run: () => href({ all: !params.all }) })
  useHotkey({ id: 'runs.compare.up', combo: 'u', scope: 'section:runs', description: 'Back to the runs list', when: () => location.pathname === '/runs/compare', run: () => navigate(`/runs${back}`) })

  const drop = (id: string) => {
    const next = ids.filter((x) => x !== id)
    useRunsUi.getState().setSelected(next)
    if (next.length >= 2) href({ ids: next })
    else navigate(`/runs${back}`)
  }

  if (ids.length < 2)
    return (
      <EmptyState
        title="Pick 2 to 4 runs to compare"
        description="Tick runs in the list and press C, or use Compare on a run."
        action={<Button size="sm" onClick={() => navigate(`/runs${back}`)}>Open the runs list</Button>}
      />
    )

  const events = res ? [...new Set(Object.values(res.metrics.events).flatMap((e) => Object.keys(e)))].sort() : []
  const xs = res ? [...new Set([...X_OPTIONS, res.metrics.x_key])] : X_OPTIONS
  const missingId = q.error instanceof ApiError && q.error.status === 404 ? /unknown run '([^']+)'/.exec(q.error.message)?.[1] : undefined
  const kinds = res ? kindsOf(res.runs) : []
  const charts = mapped ? (showAll ? mapped.charts : mapped.charts.slice(0, CAP)) : []

  return (
    <div className={s.detail} data-testid="runs-compare-view">
      <header className={s.detailHead}>
        <Link href={`/runs${back}`} className={s.backLink}>
          <ArrowLeft size={13} /> Runs
        </Link>
        <h2 className={s.h2}>Compare {ids.length} runs</h2>
        <span className={s.grow} />
        <Select size="sm" aria-label="Event" value={params.event || AUTO} onChange={(v) => href({ event: v === AUTO ? '' : v })} options={[{ value: AUTO, label: res ? `Event: ${res.metrics.event} (auto)` : 'Event: auto' }, ...events.map((e) => ({ value: e, label: e }))]} />
        <Select size="sm" aria-label="X axis" value={params.x || AUTO} onChange={(v) => href({ x: v === AUTO ? '' : v })} options={[{ value: AUTO, label: res ? `X: ${res.metrics.x_key} (auto)` : 'X: auto' }, ...xs.map((e) => ({ value: e, label: e }))]} />
      </header>

      <ul className={s.runChips} aria-label="Compared runs">
        {ids.map((id, i) => {
          const r = res?.runs.find((x) => x.id === id)
          return (
            <li key={id} className={s.runChip} data-testid="compare-run">
              <Swatch style={RUN_STYLES[i]} />
              <Link href={`/runs/${encodeURIComponent(id)}`} className={s.link} title={id}>{r?.name || id}</Link>
              {r && <Badge variant="outline">{r.kind}</Badge>}
              {r?.status && <StatusMark status={r.status} bare />}
              {r && <span className={s.dim}>{formatWhen(r.created)}</span>}
              <button type="button" className={s.chipX} aria-label={`Remove ${r?.name || id} from compare`} onClick={() => drop(id)}>
                <X size={12} />
              </button>
            </li>
          )
        })}
      </ul>

      {q.isError && (
        <div className={s.banner} role="alert" data-testid="compare-error">
          <TriangleAlert size={14} /> {(q.error as Error).message}
          {missingId && <Button size="sm" onClick={() => drop(missingId)}>Remove {missingId}</Button>}
        </div>
      )}
      {q.isPending && <div className={s.center}><Spinner size={18} label="Comparing" /></div>}
      {res && mapped && (
        <div className={s.compareBody}>
          {kinds.length > 1 && (
            <div className={s.banner} data-testid="mixed-kinds"><TriangleAlert size={14} /> Mixed run kinds ({kinds.join(', ')}). Their configs and metrics only partly overlap.</div>
          )}
          {mapped.missingEvent.length > 0 && (
            <div className={s.banner} data-testid="missing-event">
              <TriangleAlert size={14} /> No "{res.metrics.event}" rows for {mapped.missingEvent.map((id) => res.runs.find((r) => r.id === id)?.name || id).join(', ')}. Their lines are empty.
            </div>
          )}
          <section className={s.card}>
            <h3 className={s.cardTitle}>Metrics</h3>
            <div className={s.metricBar}>
              <span className={s.dim}>event {res.metrics.event}, x {mapped.xLabel}</span>
              {res.metrics.downsampled && (
                <span className={s.note} data-testid="downsampled-note">
                  Downsampled: {res.metrics.x.length} of {res.metrics.total_points} x positions are drawn
                </span>
              )}
            </div>
            {mapped.charts.length === 0 ? (
              <p className={s.dim}>No numeric metrics for this event and x axis.</p>
            ) : (
              <div className={s.charts}>
                {charts.map((c) => (
                  <PlotChart
                    key={c.key}
                    testId={`cchart-${c.key}`}
                    title={c.key}
                    xLabel={mapped.xLabel}
                    data={c.data}
                    series={ids.map((id, i) => ({ label: res.runs.find((r) => r.id === id)?.name || id, style: RUN_STYLES[i], has: c.has[i] }))}
                  />
                ))}
              </div>
            )}
            {!showAll && mapped.charts.length > CAP && <Button size="sm" onClick={() => setShowAll(true)}>Show all {mapped.charts.length} charts</Button>}
          </section>
          <section className={s.card}>
            <h3 className={s.cardTitle}>Summary</h3>
            <SummaryTable res={res} ids={ids} />
          </section>
          <section className={s.card}>
            <h3 className={s.cardTitle}>Config</h3>
            <ConfigDiff res={res} ids={ids} all={params.all} onAll={(all) => href({ all })} />
          </section>
        </div>
      )}
    </div>
  )
}
