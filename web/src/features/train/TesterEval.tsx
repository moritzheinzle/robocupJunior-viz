import { useVirtualizer } from '@tanstack/react-virtual'
import { Play, X } from 'lucide-react'
import { useMemo, useRef } from 'react'
import { useCancelJob } from '../../api/queries/jobs'
import { Badge, Button, Card, NumberField, Progress, PropRow, Section, Select, Stat, cx } from '../../ds'
import { formatPercent } from '../../lib/format'
import { useDatasets } from '../data/api'
import { isActive, useJobs, type JobInfo } from '../jobs/jobs'
import { useArtifact, useEvalModelRuns, startEvaluate } from './api'
import { ConfusionMatrix } from './ConfusionMatrix'
import { NO_FILTER, asConfusion, asErrors, asPerClass, filterErrors, sampleUrl, type ErrorRow } from './model'
import { PerClassTable } from './PerClassTable'
import { useTester } from './testerStore'
import s from './Train.module.css'

/** Start a batch evaluation of the picked model on the eval dataset. */
export async function runEvaluate(): Promise<void> {
  const t = useTester.getState()
  const dataset = t.evalDataset ?? t.dataset
  if (!t.model || !dataset) return
  const job = await startEvaluate(t.model, dataset, t.confThresh)
  if (job) t.set({ evalJobId: job.id, errFilter: NO_FILTER })
}

interface Summary {
  accuracy: number
  macro_f1: number
  avg_ms: number
  total: number
  n_errors: number
  low_conf_count: number
  dataset: string
  model: string
}

const asSummary = (v: unknown): Summary => v as Summary

function useEvalJob(): JobInfo | null {
  const jobs = useJobs()
  const id = useTester((t) => t.evalJobId)
  return useMemo(() => jobs.find((j) => j.id === id) ?? jobs.find((j) => j.kind === 'eval.model') ?? null, [jobs, id])
}

const ROW = 40

function ErrorList({ rows, dataset }: { rows: ErrorRow[]; dataset: string }) {
  const parent = useRef<HTMLDivElement>(null)
  const v = useVirtualizer({ count: rows.length, getScrollElement: () => parent.current, estimateSize: () => ROW, overscan: 8 })
  const set = useTester((t) => t.set)
  const sel = useTester((t) => t.sampleId)
  if (rows.length === 0) return <div className={s.muted}>No misclassified samples match.</div>
  return (
    <div ref={parent} className={s.errList} data-testid="error-list" data-count={rows.length}>
      <div style={{ height: v.getTotalSize(), position: 'relative' }}>
        {v.getVirtualItems().map((it) => {
          const e = rows[it.index]
          return (
            <button
              key={e.id}
              type="button"
              className={cx(s.errRow, sel === e.id && s.errRowOn)}
              style={{ transform: `translateY(${it.start}px)`, height: ROW }}
              data-testid="error-row"
              onClick={() => {
                const t = useTester.getState()
                const samePage = t.dataset === dataset && !t.classFilter // otherwise the page index means something else
                set({ source: 'sample', dataset, sampleId: e.id, classFilter: '', page: samePage ? t.page : 0 })
              }}
              title="Inspect this sample in the tester"
            >
              <img src={sampleUrl(dataset, e.id)} alt={`Sample ${e.id}`} loading="lazy" />
              <span className={cx(s.errId, 'tnum')}>#{e.id}</span>
              <span className={s.errClasses}>
                {e.true} <span className={s.dim}>→</span> <b>{e.pred}</b>
              </span>
              <span className={cx(s.errConf, 'tnum')}>{(e.conf * 100).toFixed(0)}%</span>
            </button>
          )
        })}
      </div>
    </div>
  )
}

function EvalResults({ runId, done, dataset }: { runId: string; done: boolean; dataset: string }) {
  const summary = useArtifact(runId, 'evaluation.json', done, asSummary)
  const confusion = useArtifact(runId, 'confusion.json', done, asConfusion)
  const perClass = useArtifact(runId, 'per_class.json', done, asPerClass)
  const errors = useArtifact(runId, 'errors.json', done, asErrors)
  const f = useTester((t) => t.errFilter)
  const set = useTester((t) => t.set)
  const classes = confusion.data?.classes ?? []
  const shown = useMemo(() => filterErrors(errors.data ?? [], f), [errors.data, f])
  const sm = summary.data
  if (!done) return null
  return (
    <div className={s.evalResults} data-testid="eval-results">
      {sm && (
        <div className={s.muted} data-testid="eval-source">
          Results for {sm.model} on {sm.dataset}
        </div>
      )}
      {sm && (
        <div className={s.stats}>
          <Stat label="Accuracy" value={(sm.accuracy * 100).toFixed(1)} unit="%" />
          <Stat label="Macro F1" value={(sm.macro_f1 * 100).toFixed(1)} unit="%" />
          <Stat label="Samples" value={sm.total} />
          <Stat label="Misclassified" value={sm.n_errors} />
          <Stat label="Low confidence" value={sm.low_conf_count} />
          <Stat label="Latency" value={sm.avg_ms.toFixed(2)} unit="ms" />
        </div>
      )}
      <div className={s.resultCols}>
        <Card>
          <h3 className={s.cardTitle}>Confusion matrix</h3>
          {confusion.data ? (
            <ConfusionMatrix data={confusion.data} active={f.trueClass && f.predClass ? { trueClass: f.trueClass, predClass: f.predClass } : null} onCell={(t, p) => set({ errFilter: { ...f, trueClass: t, predClass: p } })} />
          ) : (
            <div className={s.muted}>Loading…</div>
          )}
        </Card>
        <Card flush>
          <h3 className={s.cardTitle} style={{ padding: 'var(--space-3) var(--space-3) 0' }}>
            Per class
          </h3>
          <PerClassTable rows={perClass.data ?? []} />
        </Card>
      </div>
      <Card>
        <div className={s.errHead}>
          <h3 className={s.cardTitle}>
            Misclassified <Badge variant="outline">{shown.length === (errors.data?.length ?? 0) ? shown.length : `${shown.length} of ${errors.data?.length ?? 0}`}</Badge>
          </h3>
          <div className={s.errFilters}>
            <Select
              size="sm"
              aria-label="True class"
              value={f.trueClass || '__any'}
              options={[{ value: '__any', label: 'True: any' }, ...classes.map((c) => ({ value: c, label: `True: ${c}` }))]}
              onChange={(v) => set({ errFilter: { ...f, trueClass: v === '__any' ? '' : v } })}
            />
            <Select
              size="sm"
              aria-label="Predicted class"
              value={f.predClass || '__any'}
              options={[{ value: '__any', label: 'Predicted: any' }, ...classes.map((c) => ({ value: c, label: `Predicted: ${c}` }))]}
              onChange={(v) => set({ errFilter: { ...f, predClass: v === '__any' ? '' : v } })}
            />
            <span className={s.dim}>Confidence ≥</span>
            <span className={s.confBox}>
              <NumberField size="sm" aria-label="Minimum confidence" value={f.minConf} min={0} max={1} step={0.05} onChange={(v) => set({ errFilter: { ...f, minConf: v } })} />
            </span>
            <Button size="sm" variant="ghost" onClick={() => set({ errFilter: NO_FILTER })} disabled={!f.trueClass && !f.predClass && f.minConf === 0}>
              Clear
            </Button>
          </div>
        </div>
        <ErrorList rows={shown} dataset={dataset} />
      </Card>
    </div>
  )
}

/** Batch evaluation of the picked model on a whole dataset, with confusion, per-class table and the misclassified list. */
export function TesterEval() {
  const model = useTester((t) => t.model)
  const dataset = useTester((t) => t.dataset)
  const evalDataset = useTester((t) => t.evalDataset)
  const conf = useTester((t) => t.confThresh)
  const set = useTester((t) => t.set)
  const { data: datasets = [] } = useDatasets()
  const job = useEvalJob()
  const cancel = useCancelJob()
  const active = job != null && isActive(job)
  const { data: runs = [] } = useEvalModelRuns(active)
  const target = evalDataset && datasets.some((d) => d.name === evalDataset) ? evalDataset : (dataset ?? datasets[0]?.name ?? null)
  const finished = job?.state === 'succeeded' ? job : null
  // The run shown: this session's finished job, else the newest succeeded evaluation run.
  const latest = runs.find((r) => r.status === 'succeeded')
  const runId = finished?.run_id ?? latest?.id ?? null
  const runInfo = runId ? runs.find((r) => r.id === runId) : undefined
  const resultDataset = String(runInfo?.inputs?.dataset ?? target ?? '')
  return (
    <Section title="Batch evaluation" card>
      <div className={s.evalBar}>
        <PropRow label="Dataset">
          <Select size="sm" className={s.fullSelect} aria-label="Evaluation dataset" value={target ?? ''} options={datasets.map((d) => ({ value: d.name, label: `${d.name} (${d.count})` }))} onChange={(v) => set({ evalDataset: v })} />
        </PropRow>
        <PropRow label="Confidence" hint="Below counts as low">
          <NumberField size="sm" aria-label="Confidence threshold" value={conf} min={0} max={1} step={0.05} onChange={(v) => set({ confThresh: v })} />
        </PropRow>
        {active ? (
          <Button icon={<X />} onClick={() => cancel.mutate(job.id)} data-testid="eval-cancel">
            Cancel
          </Button>
        ) : (
          <Button variant="primary" icon={<Play />} disabled={!model || !target} onClick={() => void runEvaluate()} data-testid="eval-start">
            Evaluate
          </Button>
        )}
      </div>
      {active && (
        <div className={s.evalProgress} data-testid="eval-progress">
          <Progress value={job.state === 'running' ? job.progress : null} label="Evaluation progress" />
          <div className={s.statusFoot}>
            <span>{job.progress_text || 'Waiting…'}</span>
            <span className="tnum">{job.progress != null ? formatPercent(job.progress) : ''}</span>
          </div>
        </div>
      )}
      {job && !active && job.state !== 'succeeded' && <p className={s.errText}>{job.state === 'failed' ? (job.error ?? 'Evaluation failed') : 'Evaluation cancelled.'}</p>}
      {runId && !active && <EvalResults runId={runId} done dataset={resultDataset} />}
    </Section>
  )
}
