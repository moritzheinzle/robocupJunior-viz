import { Brain, Play, Rocket, Sparkles, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useCancelJob } from '../../api/queries/jobs'
import { getPath, useSettings } from '../../api/queries/settings'
import { Badge, Button, Card, EmptyState, KeyHint, Progress, Select, Spinner, Stat, toast } from '../../ds'
import { deployToRobot, useModelInActiveTab } from '../vision/pipelineBridge'
import { formatDuration, formatPercent } from '../../lib/format'
import { formatCombo } from '../../lib/hotkeys'
import { isActive, useJobs, type JobInfo } from '../jobs/jobs'
import { Link } from 'wouter'
import { useArtifact, useJobDetail, useRun, useRunMetrics, useTrainRuns } from './api'
import { Chart } from './Chart'
import { ConfusionMatrix } from './ConfusionMatrix'
import { asConfusion, asPerClass, curvesFromMetrics, detailFraction, detailText, finalFromMetrics, type FinalStats, type RunRecord } from './model'
import { PerClassTable } from './PerClassTable'
import { runTraining, useTrain } from './store'
import { TrainForm } from './TrainForm'
import s from './Train.module.css'

const STATE_BADGE: Record<string, 'neutral' | 'outline' | 'danger'> = { queued: 'outline', running: 'neutral', succeeded: 'outline', failed: 'danger', cancelled: 'outline' }

/** The training job the screen follows: the started one, else the newest train job. */
function useTrainJob(): JobInfo | null {
  const jobs = useJobs()
  const id = useTrain((t) => t.jobId)
  return useMemo(() => jobs.find((j) => j.id === id) ?? jobs.find((j) => j.kind === 'train') ?? null, [jobs, id])
}

function StatusCard({ job }: { job: JobInfo | null }) {
  const cancel = useCancelJob()
  const detail = useJobDetail(job)
  const { data: settings } = useSettings()
  const active = job != null && isActive(job)
  const frac = detail ? detailFraction(detail) : (job?.progress ?? null)
  return (
    <Card className={s.status} data-testid="train-status">
      <div className={s.statusTop}>
        <div className={s.statusText}>
          {active ? (
            <>
              <Spinner size={14} />
              <span data-testid="train-detail">{detail ? detailText(detail) : job.progress_text || 'Starting…'}</span>
            </>
          ) : job ? (
            <>
              <Badge variant={STATE_BADGE[job.state]}>{job.state}</Badge>
              <span className={s.muted}>{job.state === 'failed' ? (job.error ?? 'Training failed') : job.state === 'cancelled' ? 'Cancelled. The model was not exported.' : job.state === 'succeeded' ? 'Training finished, model exported.' : job.progress_text}</span>
            </>
          ) : (
            <span className={s.muted}>No training yet. Configure on the left, then start.</span>
          )}
        </div>
        {active ? (
          <Button icon={<X />} onClick={() => cancel.mutate(job.id)} disabled={cancel.isPending} data-testid="train-cancel">
            Cancel
          </Button>
        ) : (
          <Button variant="primary" icon={<Play />} onClick={() => void runTraining()} data-testid="train-start">
            Train
            <span className={s.hintGap}>
              <KeyHint keys={formatCombo('Mod+Enter')} />
            </span>
          </Button>
        )}
      </div>
      {active && <Progress value={frac} label="Training progress" />}
      {active && frac != null && (
        <div className={s.statusFoot}>
          <span className="tnum">{formatPercent(frac)}</span>
          {detail && <span className="tnum">elapsed {formatDuration(detail.elapsedS)}</span>}
          <span className={s.dim}>{String(getPath(settings, 'train.dataset') ?? '')}</span>
        </div>
      )}
    </Card>
  )
}

function RunPicker({ runs, current }: { runs: RunRecord[]; current: string | null }) {
  const pick = useTrain((t) => t.pickRun)
  if (runs.length === 0) return null
  return (
    <Select
      size="sm"
      className={s.runSelect}
      aria-label="Training run"
      value={current ?? ''}
      placeholder="Choose run"
      options={runs.slice(0, 30).map((r) => ({ value: r.id, label: `${r.name || r.id} · ${r.status} · ${new Date(r.created * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}` }))}
      onChange={(v) => pick(v === runs[0]?.id ? null : v)}
    />
  )
}

function Results({ runId, done, fin }: { runId: string; done: boolean; fin: FinalStats | null }) {
  const confusion = useArtifact(runId, 'confusion.json', done, asConfusion)
  const perClass = useArtifact(runId, 'per_class.json', done, asPerClass)
  const [usingPipe, setUsingPipe] = useState(false)
  const [deploying, setDeploying] = useState(false)
  const [deployRunId, setDeployRunId] = useState<string | null>(null)
  const [deployError, setDeployError] = useState<string | null>(null)

  if (!done && !fin) return null

  const onUseInPipeline = async () => {
    setUsingPipe(true)
    const res = await useModelInActiveTab(runId)
    setUsingPipe(false)
    if (res.ok) toast.success(`${res.created ? 'Added' : 'Updated'} ONNX node in Vision tab`)
    else toast.error(res.error ?? 'Failed to update pipeline')
  }

  const onDeploy = async () => {
    setDeploying(true)
    setDeployError(null)
    const res = await deployToRobot({ targets: ['model'], model: `run:${runId}` })
    setDeploying(false)
    if (res.ok && res.job?.run_id) setDeployRunId(res.job.run_id)
    else if (!res.ok) setDeployError(res.error ?? 'Deploy failed')
  }

  return (
    <div className={s.results} data-testid="train-results">
      {fin && (
        <div className={s.stats}>
          <Stat label="Accuracy" value={(fin.accuracy * 100).toFixed(1)} unit="%" />
          <Stat label="Macro F1" value={(fin.macroF1 * 100).toFixed(1)} unit="%" />
          <Stat label="Latency" value={fin.msPerRoi.toFixed(2)} unit="ms/ROI" />
          {fin.params != null && <Stat label="Parameters" value={fin.params.toLocaleString('en')} />}
          {fin.onnxKb != null && <Stat label="ONNX" value={fin.onnxKb.toFixed(0)} unit="kB" />}
        </div>
      )}
      {done && (
        <div className={s.statusTop} data-testid="train-workflow-actions">
          <Button size="sm" icon={<Sparkles />} loading={usingPipe} onClick={() => void onUseInPipeline()} data-testid="train-use-pipeline">
            Use in pipeline
          </Button>
          <Button size="sm" icon={<Rocket />} loading={deploying} onClick={() => void onDeploy()} data-testid="train-deploy">
            Deploy to robot
          </Button>
          {deployRunId && (
            <Link href={`/runs/${deployRunId}`} className={s.link} data-testid="train-deploy-run">
              View deploy run
            </Link>
          )}
          {deployError && <span className={s.muted} data-testid="train-deploy-error">{deployError}</span>}
        </div>
      )}
      <div className={s.resultCols}>
        <Card>
          <h3 className={s.cardTitle}>Confusion matrix</h3>
          {confusion.data ? <ConfusionMatrix data={confusion.data} /> : <div className={s.muted}>{confusion.isError ? 'No confusion matrix for this run.' : 'Loading…'}</div>}
        </Card>
        <Card flush>
          <h3 className={s.cardTitle} style={{ padding: 'var(--space-3) var(--space-3) 0' }}>
            Per class
          </h3>
          <PerClassTable rows={perClass.data ?? []} />
        </Card>
      </div>
    </div>
  )
}

/** Right column: status, live curves, results of the followed or picked run. */
export function TrainMonitor() {
  const job = useTrainJob()
  const picked = useTrain((t) => t.pickedRunId)
  const active = job != null && isActive(job)
  const { data: runs = [] } = useTrainRuns(active)
  const runId = picked ?? job?.run_id ?? runs[0]?.id ?? null
  const run = useRun(runId)
  const metrics = useRunMetrics(runId)
  const curves = useMemo(() => curvesFromMetrics(metrics), [metrics])
  const fin = useMemo(() => finalFromMetrics(metrics), [metrics])
  const done = run.data?.status === 'succeeded' || (picked == null && job?.run_id === runId && job?.state === 'succeeded')
  return (
    <div className={s.monitor}>
      {picked == null && <StatusCard job={job} />}
      {picked != null && (
        <Card className={s.status}>
          <div className={s.statusTop}>
            <span className={s.muted}>Showing an earlier run.</span>
            <Button size="sm" onClick={() => useTrain.getState().pickRun(null)}>
              Back to latest
            </Button>
          </div>
        </Card>
      )}
      {runId == null ? (
        <EmptyState icon={<Brain />} title="No training runs yet" description="Pick a dataset, tune the settings and press Train. Loss and accuracy appear here live." />
      ) : (
        <>
          <div className={s.monitorHead}>
            <RunPicker runs={runs} current={runId} />
            {curves.best && (
              <span className={s.best} data-testid="train-best">
                best val acc <b className="tnum">{(curves.best.valAcc * 100).toFixed(1)}%</b> at epoch {curves.best.epoch}
              </span>
            )}
            <Link href={`/runs/${runId}`} className={s.link}>
              Open run
            </Link>
          </div>
          <Card className={s.charts}>
            <Chart
              title="Loss"
              testId="chart-loss"
              data={curves.loss}
              xMax={curves.epochs}
              series={[
                { label: 'train', tone: 'muted', dash: [5, 4] },
                { label: 'val', tone: 'strong', width: 2 },
              ]}
            />
            <Chart
              title="Accuracy"
              testId="chart-acc"
              data={curves.acc}
              xMax={curves.epochs}
              yRange={[0, 1]}
              percent
              series={[
                { label: 'train', tone: 'muted', dash: [5, 4] },
                { label: 'val', tone: 'strong', width: 2 },
              ]}
            />
          </Card>
          <Results runId={runId} done={done} fin={fin} />
        </>
      )}
    </div>
  )
}

export function TrainTab() {
  return (
    <div className={s.train} data-testid="train-tab">
      <TrainForm />
      <TrainMonitor />
    </div>
  )
}
