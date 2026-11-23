import { useQueryClient } from '@tanstack/react-query'
import { Film, LocateFixed, Play, Plus, Square, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Badge, Button, Dialog, EmptyState, IconButton, NumberField, Progress, Segmented, Select, Table, type Column } from '../../../ds'
import { formatDuration } from '../../../lib/format'
import { useJobs } from '../../jobs/jobs'
import {
  activeEvalJob,
  addActiveTab,
  addCombo,
  effectiveSelection,
  jumpToPose,
  loadReplay,
  removeCombo,
  startEval,
  stopEval,
  useComboVictims,
  useEvalCombos,
  useEvalRows,
  useEvalRuns,
  useFinalMap,
  useLiveMap,
} from './evalApi'
import { EvalMap } from './EvalMap'
import { setEvalConfig, useEvalConfig, useEvalUi } from './evalStore'
import { artifactUrl, statusLabel, statusVariant, type ComboRow, type VictimEntry } from './model'
import s from './EvalDrawer.module.css'

const COLUMNS: Column<ComboRow>[] = [
  { key: 'combo', header: 'Pipeline', cell: (r) => r.combo, sortValue: (r) => r.combo },
  { key: 'f1', header: 'F1', align: 'right', mono: true, cell: (r) => r.f1.toFixed(2), sortValue: (r) => r.f1, width: 48 },
  { key: 'tp', header: 'TP', align: 'right', mono: true, cell: (r) => r.tp, sortValue: (r) => r.tp, width: 36 },
  { key: 'fp', header: 'FP', align: 'right', mono: true, cell: (r) => r.fp, sortValue: (r) => r.fp, width: 36 },
  { key: 'fn', header: 'FN', align: 'right', mono: true, cell: (r) => r.fn, sortValue: (r) => r.fn, width: 36 },
  { key: 'map', header: 'Map %', align: 'right', mono: true, cell: (r) => r.mapPct.toFixed(1), sortValue: (r) => r.mapPct, width: 56 },
  { key: 'ms', header: 'ms', align: 'right', mono: true, cell: (r) => r.visionMs.toFixed(1), sortValue: (r) => r.visionMs, width: 56 },
  { key: 'speed', header: 'm/s', align: 'right', mono: true, cell: (r) => r.speed.toFixed(2), sortValue: (r) => r.speed, width: 56 },
]

function ConfigPane({ running, progress, text, jobId }: { running: boolean; progress: number | null; text: string; jobId?: string }) {
  const cfg = useEvalConfig()
  const { data: combos = [] } = useEvalCombos()
  const [file, setFile] = useState('')
  const sel = useMemo(() => new Set(effectiveSelection(cfg, combos)), [cfg, combos])
  const set = (ids: Iterable<string>) => void setEvalConfig({ selected: [...ids] })
  const addFile = async () => {
    const p = file.trim()
    if (p && (await addCombo(`file:${p}`))) setFile('')
  }
  const toggle = (id: string) => {
    const n = new Set(sel)
    if (!n.delete(id)) n.add(id)
    set(n)
  }
  return (
    <section className={s.config} aria-label="Evaluation setup">
      <div className={s.listHead}>
        <span className={s.caption}>
          Pipelines <span className="tnum">({sel.size}/{combos.length})</span>
        </span>
        <span className={s.listActions}>
          <button type="button" className={s.link} onClick={() => set(combos.map((c) => c.id))}>
            All
          </button>
          <button type="button" className={s.link} onClick={() => set([])}>
            None
          </button>
        </span>
      </div>
      <ul className={s.combos} data-testid="eval-combos">
        {combos.map((c) => (
          <li key={c.id}>
            <label className={s.combo}>
              <input type="checkbox" checked={sel.has(c.id)} onChange={() => toggle(c.id)} disabled={running} />
              <span className={s.comboName} title={c.kind === 'preset' ? c.name : c.file_path || c.id}>
                {c.name}
              </span>
              {c.removable && (
                <button type="button" className={s.remove} aria-label={`Remove ${c.name}`} onClick={() => void removeCombo(c.id)} disabled={running}>
                  <X size={12} />
                </button>
              )}
            </label>
          </li>
        ))}
      </ul>
      <div className={s.addRow}>
        <input
          className={s.fileInput}
          value={file}
          placeholder="pipeline.json"
          aria-label="Pipeline file"
          spellCheck={false}
          disabled={running}
          onChange={(e) => setFile(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && void addFile()}
        />
        <Button size="sm" icon={<Plus />} disabled={running || !file.trim()} onClick={() => void addFile()} data-testid="eval-add-file">
          File
        </Button>
        <Button size="sm" icon={<Plus />} disabled={running} onClick={() => void addActiveTab()} data-testid="eval-add-tab" title="Evaluate the graph of the active Vision tab (snapshot when the run starts)">
          Active tab
        </Button>
      </div>
      <div className={s.params}>
        <NumberField size="sm" label="Sec" min={2} max={600} step={1} value={cfg.maxSimS} onChange={(v) => void setEvalConfig({ maxSimS: v })} aria-label="Max time" disabled={running} />
        <NumberField size="sm" label="m/s" min={0.1} max={0.6} step={0.02} value={cfg.speed} onChange={(v) => void setEvalConfig({ speed: v })} aria-label="m/s" disabled={running} />
        <NumberField size="sm" label="Hz" min={1} max={60} step={1} value={cfg.camHz} onChange={(v) => void setEvalConfig({ camHz: v })} aria-label="Cam rate" disabled={running} />
      </div>
      <div className={s.runRow}>
        {running ? (
          <>
            <Button size="sm" variant="danger" icon={<Square />} onClick={() => jobId && void stopEval(jobId)} data-testid="eval-stop">
              Stop
            </Button>
            <div className={s.progress}>
              <Progress value={progress} label="Evaluation progress" />
              <span className={s.progressText} data-testid="eval-progress">
                {text}
              </span>
            </div>
          </>
        ) : (
          <Button size="sm" variant="primary" icon={<Play />} disabled={sel.size === 0} onClick={() => void startEval()} data-testid="eval-run">
            Run evaluation
          </Button>
        )}
      </div>
    </section>
  )
}

function Thumb({ runId, path, label, onOpen }: { runId: string; path: string | null; label: string; onOpen: (src: string, label: string) => void }) {
  if (!path) return <div className={s.thumbEmpty}>No {label.toLowerCase()}</div>
  const src = artifactUrl(runId, path)
  return (
    <button type="button" className={s.thumb} onClick={() => onOpen(src, label)} aria-label={`Enlarge ${label.toLowerCase()}`}>
      <img src={src} alt={label} />
      <span>{label}</span>
    </button>
  )
}

function Breakdown({ runId, row }: { runId: string; row: ComboRow }) {
  const { data: victims = [], isLoading } = useComboVictims(runId, row.slug)
  const [idx, setIdx] = useState(0)
  const [big, setBig] = useState<{ src: string; label: string } | null>(null)
  useEffect(() => setIdx(0), [row.slug, runId])
  const v: VictimEntry | undefined = victims[Math.min(idx, victims.length - 1)]
  return (
    <section className={s.breakdown} aria-label="Victim breakdown" data-testid="eval-breakdown">
      <div className={s.bdHead}>
        <span className={s.caption} title={row.combo}>
          Victims <span className={s.muted}>{row.combo}</span>
        </span>
        <Button size="sm" icon={<Film />} disabled={row.replayFrames < 2} onClick={() => void loadReplay(runId, row.slug)} data-testid="eval-load-replay">
          Load replay
        </Button>
      </div>
      <div className={s.victimTable}>
        <Table<VictimEntry>
          aria-label="Victim matches"
          rows={victims}
          rowKey={(r) => String(r.index)}
          selectedKey={v ? String(v.index) : null}
          onSelect={(k) => setIdx(victims.findIndex((x) => String(x.index) === k))}
          empty={isLoading ? 'Loading' : 'No victims in this maze'}
          columns={[
            {
              key: 'exp',
              header: 'Expected',
              cell: (r) => <span title={`Detected: ${r.detected}`}>{r.expected}</span>,
            },
            { key: 'st', header: 'Status', cell: (r) => <Badge variant={statusVariant(r.status)}>{statusLabel(r.status)}</Badge>, width: 116 },
          ]}
        />
      </div>
      {v && (
        <div className={s.detail}>
          <Thumb runId={runId} path={v.snapshot} label="Snapshot" onOpen={(src, label) => setBig({ src, label })} />
          <Thumb runId={runId} path={v.annotated} label="Annotated" onOpen={(src, label) => setBig({ src, label })} />
          <div className={s.detailInfo}>
            <span className={s.muted}>{v.conf > 0 ? `${v.detected} (conf ${v.conf.toFixed(2)}, ${formatDuration(v.simTimeS)})` : 'not detected'}</span>
            <Button size="sm" icon={<LocateFixed />} disabled={!v.pose} onClick={() => v.pose && void jumpToPose(v.pose)} data-testid="eval-jump">
              Jump to pose
            </Button>
          </div>
        </div>
      )}
      <Dialog open={big !== null} onOpenChange={(o) => !o && setBig(null)} title={big?.label ?? ''} width={720}>
        {big && <img className={s.big} src={big.src} alt={big.label} />}
      </Dialog>
    </section>
  )
}

/** Bottom drawer of the Arena: pick pipelines, run an evaluation, browse its results. */
export function EvalDrawer() {
  const qc = useQueryClient()
  const jobs = useJobs()
  const job = activeEvalJob(jobs)
  const running = !!job
  const { data: runs = [] } = useEvalRuns(running)
  const [picked, setPicked] = useState<string | null>(null)
  const [slug, setSlug] = useState<string | null>(null)
  const runId = picked ?? job?.run_id ?? runs[0]?.id ?? null
  const { data: rows = [] } = useEvalRows(runId, running && runId === job?.run_id)
  const row = rows.find((r) => r.slug === slug) ?? null
  const [tabPick, setTabPick] = useState<'map' | 'victims' | null>(null)
  // map while a run is going or nothing is picked, the victim breakdown once a finished pipeline is picked
  const tab = tabPick ?? (row && !running ? 'victims' : 'map')
  const { data: live } = useLiveMap(running)
  const showLive = running && !row && !!live
  const { data: finalMap, isLoading: mapLoading } = useFinalMap(runId, row?.slug ?? rows[0]?.slug ?? null)
  const mapTitle = showLive ? `Live · ${live!.combo}` : `Final · ${row?.combo ?? rows[0]?.combo ?? ''}`

  // a new job takes over the results view; when it ends refresh the run list once
  const prevJob = useRef<string | undefined>(undefined)
  useEffect(() => {
    if (job?.id && job.id !== prevJob.current) {
      setPicked(null)
      setTabPick(null)
    }
    if (!job && prevJob.current) {
      void qc.invalidateQueries({ queryKey: ['eval'] })
    }
    prevJob.current = job?.id
  }, [job, qc])
  useEffect(() => setSlug(null), [runId])

  const runOptions = runs.map((r) => ({
    value: r.id,
    label: `${new Date(r.created * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}  ${r.status === 'running' ? 'running' : `${r.summary?.combos ?? 0} pipelines`}`,
  }))

  return (
    <div className={s.drawer} data-testid="eval-drawer" aria-label="Evaluation">
      <header className={s.head}>
        <h2 className={s.title}>Evaluation</h2>
        {runs.length > 0 && runId && (
          <Select size="sm" className={s.runPick} aria-label="Evaluation run" value={runId} options={runOptions} onChange={(v) => setPicked(v)} />
        )}
        <div className={s.grow} />
        <IconButton size="sm" label="Close evaluation" icon={<X />} keys="E" onClick={() => useEvalUi.getState().setOpen(false)} />
      </header>
      <div className={s.body}>
        <ConfigPane running={running} progress={job?.progress ?? null} text={job?.progress_text ?? ''} jobId={job?.id} />
        <section className={s.results} aria-label="Results">
          {rows.length === 0 ? (
            <EmptyState title={running ? 'Waiting for the first pipeline to finish' : 'No results yet'} description={running ? undefined : 'Select pipelines and run an evaluation.'} />
          ) : (
            <Table<ComboRow>
              aria-label="Evaluation results"
              columns={COLUMNS}
              rows={rows}
              rowKey={(r) => r.slug}
              selectedKey={slug}
              onSelect={(k) => {
                setSlug(k)
                setTabPick(null)
              }}
            />
          )}
        </section>
        <section className={s.side} aria-label="Map and victims">
          <div className={s.sideTabs}>
            <Segmented<'map' | 'victims'>
              size="sm"
              aria-label="Detail view"
              value={tab}
              onChange={setTabPick}
              options={[
                { value: 'map', label: 'Map' },
                { value: 'victims', label: 'Victims' },
              ]}
            />
          </div>
          <div className={s.sideBody}>
            {tab === 'map' ? (
              showLive ? (
                <EvalMap map={live!} title={mapTitle} />
              ) : finalMap ? (
                <EvalMap map={finalMap} title={mapTitle} />
              ) : (
                <EmptyState
                  title={mapLoading ? 'Loading map' : rows.length ? 'No map stored for this run' : running ? 'Waiting for the map' : 'No map yet'}
                  description={rows.length || running ? undefined : 'The SLAM map appears while an evaluation runs.'}
                />
              )
            ) : row && runId ? (
              <Breakdown runId={runId} row={row} />
            ) : (
              <EmptyState title="Select a pipeline" description="Per-victim results, snapshots and replay appear here." />
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
