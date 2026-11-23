import { Camera, Play, Trash2, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'wouter'
import { getPath, useSettings } from '../../api/queries/settings'
import { Badge, Button, Card, ConfirmDialog, Dialog, Progress, Select, Switch } from '../../ds'
import { isActive, useJobs, type JobInfo } from '../jobs/jobs'
import { StreamCanvas } from '../stream/StreamCanvas'
import { applyCalibration, cancelJob, captureFrame, clearSet, refreshCalibStatus, runCalibration, useCalibArtifact, useCalibFolders, useCalibStatus, useRobotStatus, useRunsOfKind, type Result } from './api'
import { StateBadge } from './ConnectionCard'
import { RobotField } from './fields'
import { asCalibMeta, calibResult, formatLens, lensFromArtifact, lensRows, linkView, shouldAutoCapture, type CalibResult, type Lens } from './model'
import { useRobot } from './store'
import s from './Robot.module.css'

const LENS_LABEL: Record<string, string> = { fov_deg: 'FOV (deg)', k1: 'k1', k2: 'k2', k3: 'k3', k4: 'k4', cx_norm: 'cx (norm)', cy_norm: 'cy (norm)', fx_norm: 'fx (norm)', fy_norm: 'fy (norm)', aspect_ratio: 'Aspect' }

function useCalibJob(): JobInfo | null {
  const jobs = useJobs()
  const id = useRobot((r) => r.calibJobId)
  return useMemo(() => jobs.find((j) => j.id === id) ?? jobs.find((j) => j.kind === 'calib') ?? null, [jobs, id])
}

/** Start a calibration run (also used by the palette command). Returns the inline error, or '' when started. */
export async function startCalibRun(folder?: string): Promise<string> {
  const r = await runCalibration(folder)
  if (!r.ok) return `${r.status === 0 ? '' : `${r.status}: `}${r.message}`
  useRobot.getState().setCalibJob(r.data.id)
  return ''
}

function CaptureCard() {
  const { status, serverNowMs } = useRobotStatus()
  const { data: set } = useCalibStatus()
  const view = linkView(status, 'calib', serverNowMs)
  const auto = useRobot((r) => r.autoCapture)
  const setAuto = useRobot((r) => r.setAutoCapture)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [force, setForce] = useState(false)
  const [found, setFound] = useState<boolean | null>(null)
  const track = useRef<{ lastAt: number; lastCorners: number[][] | null; busy: boolean }>({ lastAt: 0, lastCorners: null, busy: false })
  const live = view === 'connected'
  const locked = !!set?.run_active

  // Auto-capture never outlives this tab or a connection that went away.
  useEffect(() => () => useRobot.getState().setAutoCapture(false), [])
  useEffect(() => {
    if (!live && auto) setAuto(false)
  }, [live, auto, setAuto])
  useEffect(() => {
    if (auto) track.current = { lastAt: 0, lastCorners: null, busy: false }
  }, [auto])

  const capture = async (f: boolean) => {
    setBusy(true)
    setErr('')
    const r: Result<unknown> = await captureFrame(f)
    setBusy(false)
    if (!r.ok) setErr(`${r.status === 0 ? '' : `${r.status}: `}${r.message}`)
    return r
  }

  const onFrame = (fr: { meta: unknown }) => {
    const m = asCalibMeta(fr.meta)
    if (m) setFound(m.found)
    if (!auto || !m) return
    const t = track.current
    if (!shouldAutoCapture({ found: m.found, corners: m.corners, now: Date.now(), lastAt: t.lastAt, lastCorners: t.lastCorners, busy: t.busy })) return
    t.busy = true
    void captureFrame(false).then((r) => {
      t.busy = false
      if (r.ok) {
        t.lastAt = Date.now()
        t.lastCorners = m.corners
      } else {
        useRobot.getState().setAutoCapture(false)
        setErr(`Auto-capture stopped: ${r.status === 0 ? '' : `${r.status}: `}${r.message}`)
      }
    })
  }

  const count = set?.count ?? 0
  const min = set?.min_views ?? 3
  return (
    <Card className={s.card} data-testid="calib-capture">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Capture</h3>
        <StateBadge view={view} testId="calib-link-state" />
      </header>
      <div className={s.stage} data-testid="calib-stage" data-found={found == null ? '' : String(found)}>
        {live ? (
          <StreamCanvas
            streamKey="robot.calib"
            className={s.stream}
            onFrame={onFrame}
            overlay={(meta) => {
              const m = asCalibMeta(meta)
              return m?.corners.map((c, i) => <circle key={i} cx={c[0]} cy={c[1]} r={3.5} className={s.corner} />)
            }}
          >
            <div className={s.tag} data-testid="calib-found">
              {found ? 'Board found' : 'No board'}
            </div>
          </StreamCanvas>
        ) : (
          <div className={s.stageMsg} data-testid="calib-msg">
            <strong>No live camera</strong>
            <span>{status?.configured ? 'Connect the calibration server on Overview to see the camera and detected corners.' : 'Set the robot host on Overview first.'}</span>
          </div>
        )}
      </div>
      <div className={s.countRow} data-testid="calib-count" data-count={count}>
        <span className="tnum">
          {count} image{count === 1 ? '' : 's'}
        </span>
        <span className={s.dim}>
          {count >= min ? `enough to calibrate (at least ${min})` : `need at least ${min}`}
          {set?.image_size ? ` · ${set.image_size[0]}×${set.image_size[1]}` : ''}
          {set?.board ? ` · board ${set.board.cols}×${set.board.rows}` : ''}
        </span>
      </div>
      {set && !set.board_matches && (
        <div className={s.note} data-testid="calib-mismatch">
          The captured set was made with another board or resolution. Clear it before capturing again.
        </div>
      )}
      {locked && <div className={s.note}>A calibration run is using the set. Capture and clear are locked until it ends.</div>}
      <div className={s.row}>
        <Button variant="primary" size="sm" icon={<Camera />} loading={busy} disabled={!live || locked} onClick={() => void capture(false)} data-testid="calib-capture-btn">
          Capture
        </Button>
        <Switch aria-label="Auto-capture" label="Auto" checked={auto} disabled={!live || locked} onChange={setAuto} />
        <Button size="sm" variant="ghost" disabled={!live || locked} onClick={() => setForce(true)} data-testid="calib-force">
          Capture anyway…
        </Button>
        <span className={s.grow} />
        <Button size="sm" icon={<Trash2 />} disabled={count === 0 || locked} onClick={() => useRobot.getState().askClear(true)} data-testid="calib-clear">
          Clear
        </Button>
      </div>
      {auto && (
        <p className={s.hint} data-testid="calib-auto-hint">
          Auto-capture takes a frame when the board is found and has moved, or every few seconds. Move the board between views. It stops when you leave this tab or on any error.
        </p>
      )}
      {err && (
        <div className={s.err} role="alert" data-testid="calib-error">
          {err}
        </div>
      )}
      <ConfirmDialog
        open={force}
        onOpenChange={setForce}
        title="Capture without a detected board?"
        description="The frame is stored even though no checkerboard was found. Such frames are ignored or can make the calibration fail. Use this only on purpose."
        confirmLabel="Capture anyway"
        onConfirm={() => void capture(true)}
      />
    </Card>
  )
}

function SettingsCard() {
  return (
    <Card className={s.card} data-testid="calib-settings">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Camera and board</h3>
      </header>
      <RobotField path="robot.calib.camera" label="Camera" />
      <RobotField path="robot.calib.resolution" label="Resolution" />
      <RobotField path="robot.calib.fps" label="FPS" />
      <RobotField path="robot.calib.format" label="Format" />
      <RobotField path="robot.calib.model" label="Lens model" />
      <RobotField path="robot.calib.detect_overlay" label="Detect overlay" hint="Draw corners on the robot stream" />
      <RobotField path="robot.calib_board.cols" label="Board columns" hint="Inner corners" />
      <RobotField path="robot.calib_board.rows" label="Board rows" hint="Inner corners" />
      <RobotField path="robot.calib_board.square_mm" label="Square size" />
      <p className={s.hint}>Changes go to a connected calibration server automatically. A set captured with another board or resolution must be cleared.</p>
    </Card>
  )
}

function RunCard() {
  const job = useCalibJob()
  const { data: set } = useCalibStatus()
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const active = job != null && isActive(job)
  const jobState = job?.state
  useEffect(() => void refreshCalibStatus(), [jobState])
  const ok = (set?.count ?? 0) >= (set?.min_views ?? 3) && set?.board_matches !== false && !set?.run_active
  const go = async (folder?: string) => {
    setBusy(true)
    setErr(await startCalibRun(folder))
    setBusy(false)
  }
  const { data: folders = [] } = useCalibFolders()
  const [folder, setFolder] = useState('')
  const chosen = folder || folders[0]?.path || ''
  return (
    <Card className={s.card} data-testid="calib-run">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Calibrate</h3>
        {job && (
          <span data-testid="calib-job-state">
            <Badge variant={job.state === 'failed' ? 'danger' : 'outline'} dot={job.state === 'running'}>
              {job.state}
            </Badge>
          </span>
        )}
      </header>
      <div className={s.row}>
        <Button variant="primary" size="sm" icon={<Play />} loading={busy} disabled={!ok || active} onClick={() => void go()} data-testid="calib-run-btn">
          Run calibration
        </Button>
        {active && (
          <Button size="sm" icon={<X />} onClick={() => void cancelJob(job.id)} data-testid="calib-cancel">
            Cancel
          </Button>
        )}
        {!ok && !active && <span className={s.dim}>{set?.board_matches === false ? 'Clear the set first.' : `Capture at least ${set?.min_views ?? 3} images.`}</span>}
      </div>
      {folders.length > 0 && (
        <div className={s.row} data-testid="calib-folder">
          <Select size="sm" aria-label="Image folder" value={chosen} options={folders.map((f) => ({ value: f.path, label: `${f.path} (${f.count})` }))} onChange={setFolder} />
          <Button size="sm" disabled={active || !chosen || set?.run_active} onClick={() => void go(chosen)} data-testid="calib-folder-btn">
            From folder
          </Button>
        </div>
      )}
      {folders.length > 0 && <div className={s.dim}>Offline: calibrates saved images with the board and lens model set above. No robot needed.</div>}
      {active && <Progress value={job.progress} label="Calibration progress" />}
      {active && <div className={s.dim}>{job.progress_text}</div>}
      {err && (
        <div className={s.err} role="alert" data-testid="calib-run-error">
          {err}
        </div>
      )}
      {job?.state === 'failed' && (
        <div className={s.err} role="alert" data-testid="calib-job-error">
          {job.error ?? 'The calibration failed.'}
        </div>
      )}
      {job?.state === 'cancelled' && <div className={s.note}>Cancelled. The captured set is unchanged.</div>}
    </Card>
  )
}

function LensTable({ rows, from, to }: { rows: ReturnType<typeof lensRows>; from: string; to: string }) {
  return (
    <table className={s.lens} data-testid="lens-table">
      <thead>
        <tr>
          <th />
          <th>{from}</th>
          <th>{to}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.field} data-changed={r.changed}>
            <td>{LENS_LABEL[r.field]}</td>
            <td className="tnum">{formatLens(r.before)}</td>
            <td className={`tnum ${r.changed ? s.changed : ''}`}>{formatLens(r.after)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function ApplyDialog({ result, onClose, onDone }: { result: CalibResult; onClose: () => void; onDone: (rows: ReturnType<typeof lensRows>) => void }) {
  const { data: settings } = useSettings()
  const art = useCalibArtifact(result.runId)
  const before = getPath(settings, 'arena.lens') as Lens | undefined
  const rows = lensRows(before, lensFromArtifact(art.data), ['fov_deg', 'k1', 'k2', 'k3', 'k4'])
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const go = async () => {
    setBusy(true)
    const snapshot = before
    const r = await applyCalibration(result.runId)
    setBusy(false)
    if (!r.ok) return void setErr(`${r.status === 0 ? '' : `${r.status}: `}${r.message}`)
    onDone(lensRows(snapshot, r.data.lens as Lens))
    onClose()
  }
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title="Apply calibration to the arena lens"
      width={460}
      description={
        <>
          Run <span className={s.mono}>{result.runId}</span>: RMS {result.rms.toFixed(3)} px, FOV {result.fov.toFixed(1)}°. This replaces the arena lens and re-renders the cameras. The lens file is not touched.
        </>
      }
      footer={
        <>
          <Button onClick={onClose} data-testid="apply-cancel">
            Cancel
          </Button>
          <Button variant="primary" loading={busy} onClick={() => void go()} data-testid="apply-confirm">
            Apply this run
          </Button>
        </>
      }
    >
      <div data-testid="apply-dialog">
        {rows.length > 0 ? <LensTable rows={rows} from="Current" to="After apply" /> : <span className={s.dim}>{art.isError ? 'The result file could not be read.' : 'Loading the result…'}</span>}
        <p className={s.hint}>The centre and focal terms are derived from the camera matrix on apply and shown afterwards.</p>
        {err && (
          <div className={s.err} role="alert" data-testid="apply-error">
            {err}
          </div>
        )}
      </div>
    </Dialog>
  )
}

function ResultCard() {
  const job = useCalibJob()
  const active = job != null && isActive(job)
  const { data: runs = [] } = useRunsOfKind('calib', active)
  const picked = useRobot((r) => r.pickedCalibRun)
  const pick = useRobot((r) => r.pickCalibRun)
  const ok = runs.filter((r) => r.status === 'succeeded' && typeof r.summary?.rms_px === 'number')
  const run = ok.find((r) => r.id === picked) ?? ok[0]
  const result = calibResult(run)
  const [open, setOpen] = useState(false)
  const [applied, setApplied] = useState<{ runId: string; rows: ReturnType<typeof lensRows> } | null>(null)
  if (!result) {
    return (
      <Card className={s.card} data-testid="calib-result-empty">
        <header className={s.cardHead}>
          <h3 className={s.cardTitle}>Result</h3>
        </header>
        <p className={s.hint}>No successful calibration yet.</p>
      </Card>
    )
  }
  return (
    <Card className={s.card} data-testid="calib-result" data-run={result.runId}>
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Result</h3>
        {result.applied && <Badge variant="outline">applied before</Badge>}
      </header>
      {ok.length > 1 && (
        <Select size="sm" aria-label="Calibration run" value={result.runId} options={ok.slice(0, 12).map((r) => ({ value: r.id, label: `${r.name || r.id} · ${new Date(r.created * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}` }))} onChange={pick} />
      )}
      <dl className={s.tele}>
        <div>
          <dt>RMS error</dt>
          <dd className="tnum" data-testid="calib-rms">
            {result.rms.toFixed(3)} px
          </dd>
        </div>
        <div>
          <dt>Field of view</dt>
          <dd className="tnum" data-testid="calib-fov">
            {result.fov.toFixed(1)}°
          </dd>
        </div>
        <div>
          <dt>Images used</dt>
          <dd className="tnum">
            {result.used} / {result.total}
          </dd>
        </div>
        <div>
          <dt>Model</dt>
          <dd>{result.model}</dd>
        </div>
      </dl>
      <div className={s.row}>
        <Button variant="primary" size="sm" onClick={() => setOpen(true)} data-testid="calib-apply">
          Apply to arena lens…
        </Button>
        <Link href={`/runs/${result.runId}`} className={s.linkText}>
          Open run
        </Link>
      </div>
      <p className={s.hint}>Nothing is applied automatically. Apply names this run and asks first.</p>
      {applied && (
        <div data-testid="calib-applied" data-run={applied.runId}>
          <div className={s.note}>
            Applied run <span className={s.mono}>{applied.runId}</span> to the arena lens. The arena cameras re-render with it.
          </div>
          <LensTable rows={applied.rows} from="Before" to="Now" />
        </div>
      )}
      {open && <ApplyDialog result={result} onClose={() => setOpen(false)} onDone={(rows) => setApplied({ runId: result.runId, rows })} />}
    </Card>
  )
}

export function CalibrateTab() {
  const { status } = useRobotStatus()
  const confirmClear = useRobot((r) => r.confirmClear)
  const askClear = useRobot((r) => r.askClear)
  const [err, setErr] = useState('')
  useEffect(() => () => useRobot.getState().askClear(false), [])
  return (
    <div className={`${s.tabGrid} ${s.tabGridWide}`}>
      <div className={s.col}>
        {!status?.configured && (
          <Card className={s.card} data-testid="calib-unconfigured">
            <p className={s.setup}>
              No robot host is set, so there is no camera to capture from. Set it on{' '}
              <Link href="/robot/overview" className={s.linkText}>
                Overview
              </Link>
              . You can still run a calibration on an existing set.
            </p>
          </Card>
        )}
        <CaptureCard />
        {err && <div className={s.err} role="alert">{err}</div>}
      </div>
      <div className={s.col}>
        <RunCard />
        <ResultCard />
        <SettingsCard />
      </div>
      <ConfirmDialog
        open={confirmClear}
        onOpenChange={askClear}
        title="Clear the captured images?"
        description="Every captured calibration image of this camera is deleted. Past calibration runs and their results are kept."
        confirmLabel="Clear images"
        destructive
        onConfirm={() => void clearSet().then((r) => setErr(r.ok ? '' : `${r.status === 0 ? '' : `${r.status}: `}${r.message}`))}
      />
    </div>
  )
}
