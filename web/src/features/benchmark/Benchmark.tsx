import { Gauge, Play, Square } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link } from 'wouter'
import { Badge, Button, EmptyState, NumberField, Progress, Section, Table, type Column } from '../../ds'
import { useEvalCombos } from '../arena/eval/evalApi'
import { useJobs, isActive } from '../jobs/jobs'
import { useMazeList } from '../maze/api'
import { cancelBenchmark, startBenchmark, useBenchmarkOptions, useBenchmarkResult, useBenchmarkRuns, useBenchmarkSelection } from './api'
import s from './Benchmark.module.css'
import { cellCount, cellsOf, foundText, matrixProblem, meanStd, NA, pct, seconds, timeText, type Aggregate, type Cell, type Victim } from './model'

function Check({ label, hint, checked, onChange }: { label: string; hint?: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className={s.check} title={hint}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{label}</span>
    </label>
  )
}

const toggle = (list: string[], id: string, on: boolean): string[] => (on ? [...list, id] : list.filter((x) => x !== id))

function Config({ busy }: { busy: boolean }) {
  const sel = useBenchmarkSelection()
  const combos = useEvalCombos().data ?? []
  const mazes = (useMazeList().data?.mazes ?? []).filter((m) => !m.error)
  const opts = useBenchmarkOptions().data
  const current = useMazeList().data?.current ?? null
  const pipelines = sel.pipelines ?? combos.filter((c) => c.default_enabled).map((c) => c.id)
  const mazeSel = sel.mazes.length ? sel.mazes : mazes.filter((m) => m.path === current).map((m) => m.path).slice(0, 1)
  const problem = opts ? matrixProblem(pipelines.length, mazeSel.length, sel.lighting.length, opts.max_cells) : null
  const n = cellCount(pipelines.length, mazeSel.length, sel.lighting.length)
  return (
    <div className={s.config} aria-label="Benchmark setup">
      <Section title={`Pipelines (${pipelines.length})`} card>
        <div className={s.list}>
          {combos.map((c) => (
            <Check key={c.id} label={c.name} hint={c.file_path || c.kind} checked={pipelines.includes(c.id)} onChange={(v) => sel.set({ pipelines: toggle(pipelines, c.id, v) })} />
          ))}
        </div>
      </Section>
      <Section title={`Mazes (${mazeSel.length})`} card>
        <div className={s.list}>
          {mazes.map((m) => (
            <Check key={m.path} label={m.name} hint={m.path} checked={mazeSel.includes(m.path)} onChange={(v) => sel.set({ mazes: toggle(mazeSel, m.path, v) })} />
          ))}
        </div>
      </Section>
      <Section title={`Lighting (${sel.lighting.length})`} card>
        {(opts?.lighting ?? []).map((l) => (
          <Check key={l.id} label={l.name} hint={l.description} checked={sel.lighting.includes(l.id)} onChange={(v) => sel.set({ lighting: toggle(sel.lighting, l.id, v) })} />
        ))}
      </Section>
      <Section title="Run" card>
        <NumberField label="Sim time per cell" size="sm" unit="s" min={2} max={600} step={1} value={sel.maxSimS} onChange={(v) => sel.set({ maxSimS: v })} />
        <p className={s.dim} data-testid="bench-cells">
          {n} cell{n === 1 ? '' : 's'} = {pipelines.length} pipelines x {mazeSel.length} mazes x {sel.lighting.length} lighting
        </p>
        {problem && <p className={s.problem}>{problem}</p>}
        <Button
          variant="primary"
          icon={<Play />}
          disabled={busy || !!problem}
          onClick={() => void startBenchmark({ pipelines, mazes: mazeSel, lighting: sel.lighting, max_sim_s: sel.maxSimS })}
        >
          Start benchmark
        </Button>
      </Section>
    </div>
  )
}

const leaderboardColumns: Column<Aggregate>[] = [
  { key: 'rank', header: '#', cell: (a) => a.pipeline && '', width: 28 },
  { key: 'pipeline', header: 'Pipeline', cell: (a) => a.pipeline, sortValue: (a) => a.pipeline },
  { key: 'f1', header: 'F1 (mean ± spread)', align: 'right', mono: true, cell: (a) => meanStd(a.f1, 2), sortValue: (a) => a.f1.mean ?? -1 },
  { key: 'tpfpfn', header: 'TP / FP / FN', align: 'right', mono: true, cell: (a) => `${a.tp} / ${a.fp} / ${a.fn}` },
  { key: 'sub', header: 'Sub-state acc.', align: 'right', mono: true, cell: (a) => pct(a.sub_accuracy), sortValue: (a) => a.sub_accuracy ?? -1 },
  { key: 'found', header: 'Found', align: 'right', mono: true, cell: (a) => `${foundText(a.found, a.expected)} (${pct(a.found_rate)})`, sortValue: (a) => a.found_rate ?? -1 },
  { key: 'time', header: 'Time to find', align: 'right', mono: true, cell: (a) => timeText(a.mean_time_found_s, a.never_found), sortValue: (a) => a.mean_time_found_s ?? 1e9 },
  { key: 'ms', header: 'ms/frame', align: 'right', mono: true, cell: (a) => meanStd(a.vision_ms, 1), sortValue: (a) => a.vision_ms.mean ?? 1e9 },
]

const cellColumns: Column<Cell>[] = [
  { key: 'maze', header: 'Maze', cell: (c) => c.maze, sortValue: (c) => c.maze },
  { key: 'light', header: 'Lighting', cell: (c) => c.lighting, sortValue: (c) => c.lighting },
  { key: 'f1', header: 'F1', align: 'right', mono: true, cell: (c) => c.f1.toFixed(2), sortValue: (c) => c.f1 },
  { key: 'tpfpfn', header: 'TP / FP / FN', align: 'right', mono: true, cell: (c) => `${c.tp} / ${c.fp} / ${c.fn}` },
  { key: 'sub', header: 'Sub-state acc.', align: 'right', mono: true, cell: (c) => pct(c.sub_accuracy) },
  { key: 'time', header: 'Time to find', align: 'right', mono: true, cell: (c) => timeText(c.mean_time_found_s, c.never_found) },
  { key: 'ms', header: 'ms/frame', align: 'right', mono: true, cell: (c) => c.vision_ms.toFixed(1), sortValue: (c) => c.vision_ms },
]

const victimColumns: Column<Victim>[] = [
  { key: 'gt', header: 'Victim (ground truth)', cell: (v) => v.gt },
  { key: 'found', header: 'Result', cell: (v) => <Badge variant={v.found ? 'neutral' : 'danger'}>{v.found ? 'found' : 'never found'}</Badge> },
  { key: 'det', header: 'Reported', cell: (v) => v.detected },
  { key: 'time', header: 'Time', align: 'right', mono: true, cell: (v) => (v.time_s == null ? NA : seconds(v.time_s)) },
  { key: 'sub', header: 'Sub-state', align: 'right', cell: (v) => (v.sub_ok == null ? NA : v.sub_ok ? 'correct' : 'wrong') },
]

const cellKey = (c: Cell) => `${c.maze}|${c.lighting}`

function Results({ runId }: { runId: string }) {
  const q = useBenchmarkResult(runId)
  const [pipe, setPipe] = useState<string | null>(null)
  const [cell, setCell] = useState<string | null>(null)
  const res = q.data
  const pipeline = pipe ?? res?.leaderboard[0]?.pipeline ?? null
  const cells = useMemo(() => (res && pipeline ? cellsOf(res, pipeline) : []), [res, pipeline])
  const picked = cells.find((c) => cellKey(c) === cell) ?? cells[0]
  if (q.isError) return <div className={`${s.banner} ${s.bannerError}`}>{q.error.message}</div>
  if (!res) return <div className={s.dim}>Loading result...</div>
  return (
    <>
      <Section title="Leaderboard" card actions={<Link href={`/runs/${encodeURIComponent(runId)}`}>Open run</Link>}>
        <Table
          aria-label="Leaderboard"
          columns={leaderboardColumns.map((c) => (c.key === 'rank' ? { ...c, cell: (a: Aggregate) => res.leaderboard.indexOf(a) + 1 } : c))}
          rows={res.leaderboard}
          rowKey={(a) => a.pipeline}
          selectedKey={pipeline}
          onSelect={(k) => {
            setPipe(k)
            setCell(null)
          }}
        />
      </Section>
      {pipeline && (
        <Section title={`${pipeline}: per maze and lighting`} card>
          <Table aria-label="Cells" columns={cellColumns} rows={cells} rowKey={cellKey} selectedKey={picked ? cellKey(picked) : null} onSelect={setCell} />
        </Section>
      )}
      {picked && (
        <Section title={`Victims: ${picked.maze} / ${picked.lighting}`} card>
          <Table aria-label="Victims" columns={victimColumns} rows={picked.victims} rowKey={(v) => String(v.index)} empty="This maze has no victims." />
        </Section>
      )}
    </>
  )
}

export function Benchmark() {
  const jobs = useJobs().filter((j) => j.kind === 'benchmark')
  const job = jobs[0]
  const active = job && isActive(job)
  const runs = useBenchmarkRuns(!!active)
  const shown = (runs.data ?? []).find((r) => r.status === 'succeeded')
  return (
    <div className={s.screen}>
      <Config busy={!!active} />
      <div className={s.results}>
        <div className={s.head}>
          <h2 className={s.grow}>Benchmark</h2>
          {active && (
            <Button icon={<Square />} variant="danger" onClick={() => void cancelBenchmark(job.id)}>
              Cancel
            </Button>
          )}
        </div>
        {active && (
          <div className={s.banner} role="status" data-testid="bench-progress">
            <div className={s.grow}>
              <div>{job.progress_text || 'Starting...'}</div>
              <Progress value={job.progress ?? null} label="Benchmark progress" />
            </div>
            <span className={s.mono}>{Math.round((job.progress ?? 0) * 100)}%</span>
          </div>
        )}
        {job?.state === 'failed' && <div className={`${s.banner} ${s.bannerError}`} role="alert">Benchmark failed: {job.error ?? 'unknown error'}</div>}
        {job?.state === 'cancelled' && <div className={s.banner} role="status">Cancelled. Partial results are not kept.</div>}
        {shown ? (
          <Results key={shown.id} runId={shown.id} />
        ) : (
          !active &&
          !runs.isPending && (
            <EmptyState icon={<Gauge />} title="No benchmark yet" description="Pick pipelines, mazes and lighting presets, then start. Each cell is one simulated run." />
          )
        )}
      </div>
    </div>
  )
}
