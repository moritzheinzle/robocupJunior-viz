import { AlertTriangle, Check, Circle, Loader, Minus, Rocket, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'wouter'
import { Badge, Button, Card, Progress, PropRow, Select, Switch } from '../../ds'
import { formatDuration } from '../../lib/format'
import { isActive, useJobs, type JobInfo } from '../jobs/jobs'
import { DeployStatus } from '../pipeline/PipelineChips'
import { useTesterModels } from '../train/api'
import { useTabs } from '../vision/api'
import { cancelJob, startDeploy, useJobLog, useRobotStatus, useRunsOfKind, type RunLite } from './api'
import { deployBlocker, deployBody, failedStep, STEP_TEXT, stepsOf, TARGETS, type DeployStep, type DeployTarget } from './model'
import { useRobot } from './store'
import s from './Robot.module.css'

const STEP_ICON: Record<DeployStep['status'], React.ReactNode> = {
  pending: <Circle size={12} />,
  running: <Loader size={12} className={s.spin} />,
  ok: <Check size={12} />,
  failed: <X size={12} />,
  cancelled: <Minus size={12} />,
  skipped: <Minus size={12} />,
}

/** Start a deploy with the current form (also used by the palette command). Returns the inline error, or '' when started. */
export async function runDeploy(): Promise<string> {
  const st = useRobot.getState()
  const r = await startDeploy(deployBody(st.deployForm))
  if (!r.ok) return `${r.status === 0 ? '' : `${r.status}: `}${r.message}`
  st.setDeployJob(r.data.id)
  return ''
}

function useDeployJob(): JobInfo | null {
  const jobs = useJobs()
  const id = useRobot((r) => r.deployJobId)
  return useMemo(() => jobs.find((j) => j.id === id) ?? jobs.find((j) => j.kind === 'deploy') ?? null, [jobs, id])
}

function Form({ active }: { active: boolean }) {
  const { status } = useRobotStatus()
  const form = useRobot((r) => r.deployForm)
  const set = useRobot((r) => r.setDeployForm)
  const { data: models = [] } = useTesterModels()
  const { data: tabs } = useTabs()
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const configured = !!status?.configured
  const blocker = deployBlocker(form, configured)

  // sensible defaults once the lists are there: the newest model, the active tab
  useEffect(() => {
    if (!form.model && models.length) {
      const pick = [...models].sort((a, b) => b.mtime - a.mtime)[0]
      set({ model: pick.id })
    }
  }, [models, form.model, set])
  useEffect(() => {
    if (!form.tab && tabs) set({ tab: tabs.active || tabs.tabs[0]?.id || '' })
  }, [tabs, form.tab, set])

  const toggle = (t: DeployTarget, on: boolean) => set({ targets: TARGETS.map((x) => x.id).filter((id) => (id === t ? on : form.targets.includes(id))) })
  const go = async () => {
    setBusy(true)
    setErr(await runDeploy())
    setBusy(false)
  }
  const known = models.some((m) => m.id === form.model)
  return (
    <Card className={s.card} data-testid="deploy-form">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Targets</h3>
      </header>
      {TARGETS.map((t) => (
        <PropRow key={t.id} label={t.label} hint={t.hint}>
          <Switch aria-label={t.label} checked={form.targets.includes(t.id)} onChange={(v) => toggle(t.id, v)} disabled={active} />
        </PropRow>
      ))}
      {form.targets.includes('model') && (
        <PropRow label="Model" hint="Train runs and files in models/">
          <Select
            size="sm"
            aria-label="Model"
            value={form.model}
            placeholder={models.length ? 'Choose model' : 'No models yet'}
            disabled={active}
            options={[
              ...(known || !form.model ? [] : [{ value: form.model, label: `${form.model} (missing)` }]),
              ...models.map((m) => ({ value: m.id, label: `${m.name} · ${m.source === 'run' ? 'train run' : m.source}` })),
            ]}
            onChange={(v) => set({ model: v })}
          />
        </PropRow>
      )}
      {form.targets.includes('vision') && (
        <PropRow label="Vision tab" hint="Its graph is exported as C++">
          <Select size="sm" aria-label="Vision tab" value={form.tab} placeholder="Choose tab" disabled={active} options={(tabs?.tabs ?? []).map((t) => ({ value: t.id, label: t.name }))} onChange={(v) => set({ tab: v })} />
        </PropRow>
      )}
      {err && (
        <div className={s.err} role="alert" data-testid="deploy-error">
          {err}
        </div>
      )}
      <div className={s.row}>
        <Button variant="primary" icon={<Rocket />} loading={busy} disabled={!!blocker || active} onClick={() => void go()} data-testid="deploy-start">
          Deploy
        </Button>
        {(blocker || active) && <span className={s.dim}>{active ? 'A deploy is running.' : blocker}</span>}
      </div>
    </Card>
  )
}

function Steps({ steps }: { steps: DeployStep[] }) {
  if (steps.length === 0) return null
  return (
    <ol className={s.steps} data-testid="deploy-steps">
      {steps.map((st) => (
        <li key={st.id} className={s.step} data-status={st.status} data-step={st.id}>
          <span className={s.stepIcon}>{STEP_ICON[st.status]}</span>
          <span className={s.stepLabel}>{st.label}</span>
          <span className={s.stepState}>{STEP_TEXT[st.status]}</span>
          <span className={s.dim}>{st.duration_s != null ? formatDuration(st.duration_s) : ''}</span>
          {st.status === 'failed' && st.message && <span className={s.stepMsg}>{st.message}</span>}
        </li>
      ))}
    </ol>
  )
}

function Log({ jobId, active }: { jobId: string; active: boolean }) {
  const lines = useJobLog(jobId)
  const ref = useRef<HTMLPreElement>(null)
  useEffect(() => {
    const el = ref.current
    if (el && active) el.scrollTop = el.scrollHeight
  }, [lines.length, active])
  return (
    <pre ref={ref} className={s.log} data-testid="deploy-log" tabIndex={0} aria-label="Deploy log">
      {lines.length ? lines.map((l) => l.line).join('\n') : active ? 'Waiting for output…' : 'No output.'}
    </pre>
  )
}

function JobCard({ job }: { job: JobInfo }) {
  const active = isActive(job)
  const { data: runs = [] } = useRunsOfKind('deploy', active)
  const run: RunLite | undefined = runs.find((r) => r.id === job.run_id)
  const steps = stepsOf(run?.summary)
  const bad = failedStep(steps)
  const [cancelling, setCancelling] = useState(false)
  const { status } = useRobotStatus()
  const vision = (run?.summary as { targets?: string[] } | undefined)?.targets?.includes('vision')
  const visionDone = job.state === 'succeeded' && vision
  return (
    <Card className={s.card} data-testid="deploy-job" data-state={job.state}>
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>{job.title}</h3>
        <span data-testid="deploy-state">
          <Badge variant={job.state === 'failed' ? 'danger' : job.state === 'running' ? 'neutral' : 'outline'} dot={job.state === 'running'}>
            {job.state}
          </Badge>
        </span>
        {active && (
          <Button size="sm" icon={<X />} loading={cancelling} onClick={() => (setCancelling(true), void cancelJob(job.id).finally(() => setCancelling(false)))} data-testid="deploy-cancel">
            Cancel
          </Button>
        )}
      </header>
      {active && <Progress value={job.state === 'running' ? job.progress : null} label="Deploy progress" />}
      <Steps steps={steps} />
      {job.state === 'failed' && (
        <div className={s.err} role="alert" data-testid="deploy-failure">
          {bad ? (
            <>
              Step <strong>{bad.label}</strong> failed{bad.message ? `: ${bad.message}` : '.'}
            </>
          ) : (
            (job.error ?? 'The deploy failed.')
          )}
        </div>
      )}
      {job.state === 'cancelled' && (
        <div className={s.note} data-testid="deploy-cancelled">
          Cancelled. Steps that had not started were skipped. A compile that was already running on the robot may still finish there.
        </div>
      )}
      {active && (
        <p className={s.hint}>
          <AlertTriangle size={11} className={s.inline} /> Cancel stops the local job and the transfer, but a compile already started on the robot may keep running there.
        </p>
      )}
      {visionDone && (
        <div className={s.note} data-testid="deploy-restart-note">
          The new vision binary is installed. A running streamer keeps using the old one: restart it on{' '}
          <Link href="/robot/overview" className={s.linkText}>
            Overview
          </Link>
          {status?.streamer.running ? ' (it is running now).' : '.'}
        </div>
      )}
      <Log jobId={job.id} active={active} />
      {job.run_id && (
        <Link href={`/runs/${job.run_id}`} className={s.linkText}>
          Open deploy run
        </Link>
      )}
    </Card>
  )
}

function History() {
  const { data: runs = [] } = useRunsOfKind('deploy', false)
  if (runs.length === 0) return null
  return (
    <Card className={s.card} data-testid="deploy-history">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Earlier deploys</h3>
      </header>
      <ul className={s.list}>
        {runs.slice(0, 6).map((r) => (
          <li key={r.id} className={s.listRow}>
            <Link href={`/runs/${r.id}`} className={s.linkText}>
              {r.name || r.id}
            </Link>
            <span className={s.dim}>{new Date(r.created * 1000).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })}</span>
            <Badge variant={r.status === 'failed' ? 'danger' : 'outline'}>{r.status}</Badge>
          </li>
        ))}
      </ul>
    </Card>
  )
}

export function DeployTab() {
  const job = useDeployJob()
  const { status } = useRobotStatus()
  const active = job != null && isActive(job)
  return (
    <div className={s.tabGrid}>
      <div className={s.col}>
        {!status?.configured && (
          <Card className={s.card} data-testid="deploy-unconfigured">
            <p className={s.setup}>
              No robot host is set. Deploying needs one: set it on{' '}
              <Link href="/robot/overview" className={s.linkText}>
                Overview
              </Link>
              .
            </p>
          </Card>
        )}
        <Form active={active} />
        <Card className={s.card}>
          <header className={s.cardHead}>
            <h3 className={s.cardTitle}>Pipeline</h3>
          </header>
          <p className={s.hint}>
            <DeployStatus />
          </p>
        </Card>
        <History />
      </div>
      <div className={s.col}>
        {job ? (
          <JobCard job={job} />
        ) : (
          <Card className={s.card} data-testid="deploy-empty">
            <p className={s.hint}>No deploy yet. Pick targets and press Deploy. Steps and the live log appear here.</p>
          </Card>
        )}
      </div>
    </div>
  )
}
