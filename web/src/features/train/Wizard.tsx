import { useQuery } from '@tanstack/react-query'
import { Check, Circle, Sparkles, TriangleAlert, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'wouter'
import { create } from 'zustand'
import { api } from '../../api/client'
import { queryClient } from '../../api/queryClient'
import { useCancelJob } from '../../api/queries/jobs'
import { Badge, Button, Card, EmptyState, Progress, Segmented, Spinner, Stat, toast } from '../../ds'
import { formatDuration, formatPercent } from '../../lib/format'
import { socket } from '../../ws/socket'
import { isActive, useJobs, type JobInfo } from '../jobs/jobs'
import { detailOf } from './api'
import { ConfusionMatrix } from './ConfusionMatrix'
import { PerClassTable } from './PerClassTable'
import s from './Train.module.css'
import w from './Wizard.module.css'
import { failureText, parseWizardDetail, stageCounter, WIZARD_KIND, wizardPhase, type StageRow, type WizardPlan, type WizardResult, type WizardSize } from './wizard'

const useWizard = create<{ jobId: string | null; setJob: (id: string | null) => void }>((set) => ({ jobId: null, setJob: (jobId) => set({ jobId }) }))

const plansQuery = {
  queryKey: ['train', 'wizard', 'plans'] as const,
  staleTime: Infinity,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/train/wizard/plans')
    if (error || !data) throw new Error('failed to load wizard plans')
    return data
  },
}

async function startWizard(size: WizardSize): Promise<void> {
  const { data, error } = await api.POST('/api/train/wizard', { body: { size } })
  if (!data) return void toast.error(detailOf(error) || 'Could not start the wizard')
  useWizard.getState().setJob(data.id)
  void queryClient.invalidateQueries({ queryKey: ['runs'] })
}

/** The job the screen follows: the started one, else the newest wizard job. */
function useWizardJob(): JobInfo | null {
  const jobs = useJobs()
  const id = useWizard((x) => x.jobId)
  return useMemo(() => jobs.find((j) => j.id === id) ?? jobs.find((j) => j.kind === WIZARD_KIND) ?? null, [jobs, id])
}

function useStages(job: JobInfo | null): StageRow[] {
  const id = job?.id ?? null
  const [state, setState] = useState<{ id: string | null; rows: StageRow[] }>({ id: null, rows: [] })
  useEffect(() => {
    if (!id) return
    return socket.subscribeTopic(`job:${id}`, (v) => {
      const rows = parseWizardDetail(v)
      if (rows) setState({ id, rows })
    })
  }, [id])
  return id && state.id === id ? state.rows : []
}

const STAGE_ICON = { pending: <Circle size={14} />, running: <Spinner size={14} />, done: <Check size={14} />, failed: <TriangleAlert size={14} />, cancelled: <X size={14} /> }

function Stages({ rows }: { rows: StageRow[] }) {
  return (
    <ol className={w.stages} data-testid="wizard-stages">
      {rows.map((r) => (
        <li key={r.key} className={w.stage} data-state={r.state} data-testid={`wizard-stage-${r.key}`}>
          <span className={w.stageIcon}>{STAGE_ICON[r.state]}</span>
          <span className={w.stageLabel}>{r.label}</span>
          <span className={s.dim}>{r.text}</span>
        </li>
      ))}
    </ol>
  )
}

function SizePicker({ plans, size, onChange, disabled }: { plans: WizardPlan[]; size: WizardSize; onChange: (v: WizardSize) => void; disabled: boolean }) {
  const plan = plans.find((p) => p.size === size) ?? plans[0]
  return (
    <Card className={w.form} data-testid="wizard-form">
      <h3 className={s.cardTitle}>Dataset size</h3>
      <Segmented<WizardSize>
        aria-label="Dataset size"
        value={size}
        onChange={onChange}
        options={plans.map((p) => ({ value: p.size, label: `${p.label} · ${p.samples.toLocaleString('en')}`, disabled }))}
      />
      {plan && (
        <>
          <p className={s.muted} data-testid="wizard-estimate">
            Time: {plan.time_estimate}. Depends on your hardware.
          </p>
          <dl className={w.settings} data-testid="wizard-settings">
            <dt>Architecture</dt>
            <dd>{plan.settings.arch} at {plan.settings.input_size} px, {plan.settings.preprocess}</dd>
            <dt>Training samples</dt>
            <dd>{plan.samples.toLocaleString('en')} (20 % kept as validation split)</dd>
            <dt>Held-out test set</dt>
            <dd>{plan.heldout_samples.toLocaleString('en')} (new seed, never trained on)</dd>
            <dt>Epochs</dt>
            <dd>up to {plan.settings.epochs}, early stopping after {plan.settings.patience} without gain</dd>
            <dt>Batch size</dt>
            <dd>{plan.settings.batch_size}</dd>
          </dl>
        </>
      )}
    </Card>
  )
}

function Status({ job, rows }: { job: JobInfo; rows: StageRow[] }) {
  const cancel = useCancelJob()
  const phase = wizardPhase(job)
  const counter = stageCounter(rows)
  return (
    <Card className={s.status} data-testid="wizard-status">
      <div className={s.statusTop}>
        <div className={s.statusText}>
          {phase === 'running' && (
            <>
              <Spinner size={14} />
              <span data-testid="wizard-text">{counter ? `Stage ${counter.index} of ${counter.total}. ` : ''}{job.progress_text || 'Starting…'}</span>
            </>
          )}
          {phase === 'failed' && (
            <>
              <Badge variant="danger">failed</Badge>
              <span className={s.muted} data-testid="wizard-error">{failureText(job)}</span>
            </>
          )}
          {phase === 'cancelled' && (
            <>
              <Badge variant="outline">cancelled</Badge>
              <span className={s.muted}>Cancelled. The generated datasets and the model were removed.</span>
            </>
          )}
          {phase === 'succeeded' && <Badge variant="outline">finished</Badge>}
        </div>
        {phase === 'running' && (
          <Button icon={<X />} onClick={() => cancel.mutate(job.id)} disabled={cancel.isPending} data-testid="wizard-cancel">
            Cancel
          </Button>
        )}
      </div>
      {phase === 'running' && <Progress value={job.progress} label="Wizard progress" />}
      <Stages rows={rows} />
    </Card>
  )
}

function Result({ runId }: { runId: string }) {
  const q = useQuery({
    queryKey: ['train', 'wizard', 'result', runId] as const,
    staleTime: 60_000,
    queryFn: async (): Promise<WizardResult> => {
      const { data, error } = await api.GET('/api/train/wizard/{run_id}', { params: { path: { run_id: runId } } })
      if (error || !data) throw new Error('no result')
      return data
    },
  })
  const r = q.data
  const per = useMemo(() => (r?.per_class ?? []).map((p) => ({ class: p.class_name, precision: p.precision, recall: p.recall, f1: p.f1, support: p.support })), [r])
  if (q.isError) return <div className={s.muted}>No result for this run.</div>
  if (!r) return <div className={s.muted}>Loading result…</div>
  return (
    <div className={s.results} data-testid="wizard-result">
      <div className={s.stats}>
        <Stat label="Accuracy (held-out)" value={(r.accuracy * 100).toFixed(1)} unit="%" />
        <Stat label="Macro F1" value={(r.macro_f1 * 100).toFixed(1)} unit="%" />
        <Stat label="Test samples" value={r.total.toLocaleString('en')} />
        {r.best_val_acc != null && <Stat label="Best val acc" value={(r.best_val_acc * 100).toFixed(1)} unit="%" />}
        {r.epochs_run != null && <Stat label="Epochs run" value={String(r.epochs_run)} />}
        <Stat label="Total time" value={formatDuration(r.elapsed_s)} />
      </div>
      <p className={s.muted} data-testid="wizard-evaluated-on">
        Evaluated on {r.evaluated_on}.
      </p>
      <div className={w.links}>
        <span className={s.dim}>model <code>{r.model}</code></span>
        <span className={s.dim}>dataset <code>{r.dataset}</code></span>
        <Link href={`/runs/${r.run_id}`} className={s.link} data-testid="wizard-run-link">Open run</Link>
        {r.train_run && <Link href={`/runs/${r.train_run}`} className={s.link}>Train run</Link>}
        {r.dataset_run && <Link href={`/runs/${r.dataset_run}`} className={s.link}>Dataset run</Link>}
      </div>
      <div className={s.resultCols}>
        <Card>
          <h3 className={s.cardTitle}>Confusion matrix</h3>
          <ConfusionMatrix data={{ classes: r.classes, matrix: r.confusion }} />
        </Card>
        <Card flush>
          <h3 className={s.cardTitle} style={{ padding: 'var(--space-3) var(--space-3) 0' }}>Per class</h3>
          <PerClassTable rows={per} />
        </Card>
      </div>
    </div>
  )
}

export function WizardTab() {
  const { data } = useQuery(plansQuery)
  const job = useWizardJob()
  const rows = useStages(job)
  const [size, setSize] = useState<WizardSize>('small')
  const [starting, setStarting] = useState(false)
  const running = job != null && isActive(job)
  const phase = wizardPhase(job)
  const start = async () => {
    setStarting(true)
    await startWizard(size)
    setStarting(false)
  }
  return (
    <div className={s.train} data-testid="wizard-tab">
      <div className={w.left}>
        {data ? <SizePicker plans={data.plans} size={size} onChange={setSize} disabled={running} /> : <Card><Spinner size={14} /></Card>}
        <Button variant="primary" icon={<Sparkles />} onClick={() => void start()} disabled={running || !data} loading={starting} data-testid="wizard-start">
          Generate, train and evaluate
        </Button>
        {data && <span className={s.dim}>Classes: {data.classes.map((c) => c.replace(/^__|__$/g, '')).join(', ')}</span>}
      </div>
      <div className={s.monitor}>
        {job ? <Status job={job} rows={rows} /> : <EmptyState icon={<Sparkles />} title="One click to a trained model" description="Pick a dataset size. The wizard generates a training set and a separate held-out test set, trains, and evaluates on the held-out set." />}
        {job && phase === 'succeeded' && job.run_id && <Result runId={job.run_id} />}
        {job && phase === 'running' && job.progress != null && <span className={s.dim}>{formatPercent(job.progress)} overall</span>}
      </div>
    </div>
  )
}
