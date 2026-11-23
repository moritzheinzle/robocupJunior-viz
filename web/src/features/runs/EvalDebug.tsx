import { useEffect, useMemo, useState } from 'react'
import { Badge, Button, EmptyState, Segmented, Select, Spinner, Switch } from '../../ds'
import { ApiError } from './api'
import { cancelJob, useDebugFrame, useDebugFrames, useDebugInfo, useDiagnose, useJobPoll } from './debugApi'
import { clampFrame, debugErrorKind, playNext, type Cam } from './debugModel'
import { DebugFrameView, type Layers } from './DebugFrameView'
import { DebugNodes } from './DebugNodes'
import { DebugTimeline } from './DebugTimeline'
import { DebugVictims } from './DebugVictims'
import s from './EvalDebug.module.css'

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}

const errText = (e: unknown): { kind: ReturnType<typeof debugErrorKind>; message: string } => {
  if (e instanceof ApiError) return { kind: debugErrorKind(e.status, e.message), message: e.message }
  return { kind: 'error', message: (e as Error)?.message ?? 'Request failed' }
}

function Replay({ runId, combo }: { runId: string; combo: string }) {
  const [cam, setCam] = useState<Cam>('left')
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [node, setNode] = useState<number | null>(null)
  const [layers, setLayers] = useState<Layers>({ gt: true, roi: true, candidates: false })
  const [jobId, setJobId] = useState<string | null>(null)
  const job = useJobPoll(jobId)
  const jobState = job.data?.state ?? null
  const list = useDebugFrames(runId, combo, jobState === 'succeeded' ? jobId : null)
  const wanted = useDebounced(frame, 60)
  const frames = list.data?.frames ?? []
  const n = frames.length
  const detailQ = useDebugFrame(runId, combo, clampFrame(wanted, n), cam, n > 0)
  const detail = detailQ.data
  const diagnose = useDiagnose(runId, combo)

  useEffect(() => {
    if (!playing || detailQ.isFetching || detailQ.isError) return
    const t = setTimeout(() => {
      const next = playNext(frame, n)
      if (next == null) setPlaying(false)
      else setFrame(next)
    }, 120)
    return () => clearTimeout(t)
  }, [playing, detailQ.isFetching, detailQ.isError, frame, n])

  const jump = (f: number, c?: Cam) => {
    setPlaying(false)
    setFrame(clampFrame(f, n))
    setCam(c ?? frames[f]?.cam ?? cam)
  }
  const diagnoseNow = () =>
    diagnose.mutate(undefined, { onSuccess: (j) => setJobId(j.id) })
  const jobView = job.data ? { state: job.data.state, progress: job.data.progress ?? null, text: job.data.progress_text } : null

  if (list.isPending) return <div className={s.center}><Spinner size={18} label="Loading frames" /></div>
  if (list.isError) {
    const e = errText(list.error)
    return <EmptyState title={e.kind === 'nodata' ? 'No debug data for this combo' : 'Could not load the frames'} description={e.message} action={<Button size="sm" onClick={() => void list.refetch()}>Retry</Button>} />
  }
  const d = list.data
  const derr = detailQ.isError ? errText(detailQ.error) : detailQ.failureReason ? errText(detailQ.failureReason) : null
  const size = { width: d.width, height: d.height }
  const setLayer = (k: keyof Layers) => (v: boolean) => setLayers((l) => ({ ...l, [k]: v }))
  return (
    <div className={s.replay}>
      <div className={s.bar}>
        <Segmented<Cam> size="sm" aria-label="Camera" value={cam} onChange={setCam} options={[{ value: 'left', label: 'Left camera' }, { value: 'right', label: 'Right camera' }]} />
        <Switch checked={layers.gt} onChange={setLayer('gt')} label="GT" aria-label="Ground truth boxes" />
        <Switch checked={layers.roi} onChange={setLayer('roi')} label="ROI" aria-label="ROI boxes" />
        <Switch checked={layers.candidates} onChange={setLayer('candidates')} label="Contours" aria-label="Contour candidates" />
        {d.stateful && <Badge variant="danger">temporal voting: single frames may differ from the eval</Badge>}
        {detail && detail.matches_recorded === false && <Badge variant="danger">differs from the eval at this frame</Badge>}
        {detail && detail.matches_recorded === true && <Badge variant="outline">matches the eval</Badge>}
      </div>
      <div className={s.grid}>
        <div className={s.left}>
          {derr?.kind === 'busy' && (
            <p role="status" className={s.notice} data-testid="debug-busy">
              {derr.message}. {detailQ.isError ? <Button size="sm" onClick={() => void detailQ.refetch()}>Retry</Button> : 'Retrying automatically.'}
            </p>
          )}
          {derr && derr.kind !== 'busy' && (
            <p role="alert" className={s.err} data-testid="debug-error">
              {derr.message} <Button size="sm" onClick={() => void detailQ.refetch()}>Retry</Button>
            </p>
          )}
          <DebugFrameView runId={runId} combo={combo} frame={clampFrame(wanted, n)} cam={cam} detail={detail} layers={layers} size={size} pending={detailQ.isFetching} />
          <DebugTimeline frames={frames} cam={cam} frame={frame} playing={playing} onFrame={setFrame} onPlaying={setPlaying} />
        </div>
        <div className={s.right}>
          <DebugVictims
            list={d}
            detail={detail}
            job={jobView}
            starting={diagnose.isPending}
            onDiagnose={diagnoseNow}
            onCancel={() => jobId && void cancelJob(jobId)}
            onJump={jump}
            error={diagnose.isError ? errText(diagnose.error).message : null}
          />
          <DebugNodes runId={runId} combo={combo} detail={detail} node={node} onNode={setNode} />
        </div>
      </div>
    </div>
  )
}

/** Debug view of an eval run: replays any evaluated frame (re-rendered from its stored pose) through the stored graph. */
export function EvalDebug({ runId }: { runId: string }) {
  const info = useDebugInfo(runId)
  const [combo, setCombo] = useState('')
  const usable = useMemo(() => (info.data?.combos ?? []).filter((c) => c.has_debug), [info.data])
  useEffect(() => {
    if (usable.length && !usable.some((c) => c.slug === combo)) setCombo(usable[0].slug)
  }, [usable, combo])

  if (info.isPending) return <div className={s.center}><Spinner size={18} label="Loading debug data" /></div>
  if (info.isError) return <EmptyState title="Could not load the debug data" description={errText(info.error).message} action={<Button size="sm" onClick={() => void info.refetch()}>Retry</Button>} />
  if (!info.data.available)
    return (
      <div data-testid="debug-nodata">
        <EmptyState title="This run has no debug data" description={info.data.reason || 'Re-run the eval to record it.'} />
      </div>
    )
  return (
    <div className={s.wrap} data-testid="eval-debug">
      {usable.length > 1 && (
        <div className={s.bar}>
          <Select size="sm" aria-label="Combo" value={combo} onChange={setCombo} options={usable.map((c) => ({ value: c.slug, label: `${c.name} (${c.frames} frames)` }))} />
        </div>
      )}
      {combo && <Replay key={combo} runId={runId} combo={combo} />}
    </div>
  )
}
