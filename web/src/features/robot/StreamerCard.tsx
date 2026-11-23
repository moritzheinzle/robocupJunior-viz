import { Play, RefreshCw, Square } from 'lucide-react'
import { useState } from 'react'
import { getPath, useSettings } from '../../api/queries/settings'
import { Badge, Button, Card, Section, Segmented } from '../../ds'
import { StreamCanvas } from '../stream/StreamCanvas'
import { setStreamerMode, streamerAction, useRobotStatus, type Result, type StreamerAction } from './api'
import { RobotField } from './fields'
import { frameView, isLive, linkView, type FrameView, type StreamerResult } from './model'
import s from './Robot.module.css'

const FRAME_TEXT: Record<Exclude<FrameView, 'live'>, { title: string; body: string }> = {
  off: { title: 'No live video', body: 'The vision link is not live (see its state under Status). Connect it to see frames.' },
  'json-only': { title: 'JSON-only mode', body: 'The streamer sends results only, no image frames. Switch the mode to Image or Both to see video.' },
  waiting: { title: 'No frame yet', body: 'Connected, but the streamer has not delivered a frame. Is it running in image or both mode?' },
  old: { title: 'Frame is old', body: 'No new frame for a few seconds. What you see is the last frame received.' },
}

/** Vision stream (`robot.vision`) with a label overlay from the telemetry, and an honest message when there is no frame. */
export function VisionStreamCard() {
  const { status, serverNowMs } = useRobotStatus()
  const { data: settings } = useSettings()
  const mode = String(getPath(settings, 'robot.streamer.mode') ?? 'both')
  const view = linkView(status, 'vision', serverNowMs)
  const l = status?.vision
  const fv = frameView(view, l, mode, serverNowMs)
  const tele = l && 'proc_ms' in (l.telemetry ?? {}) ? l.telemetry : null
  const live = isLive(view)
  return (
    <Card className={s.card} data-testid="robot-vision">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Vision stream</h3>
        {l?.frames ? <span className={s.dim}>{l.frames} frames</span> : null}
      </header>
      <div className={s.stage} data-testid="vision-stage" data-frame={fv}>
        {live && (
          <StreamCanvas streamKey="robot.vision" className={s.stream}>
            {tele && fv === 'live' && (
              <div className={s.tag} data-testid="vision-tag">
                {tele.has_victim ? `Victim ${tele.cnn || ''}`.trim() : 'No victim'}
                {tele.cog && tele.cog !== 'none' ? ` · ${tele.cog}` : ''}
              </div>
            )}
          </StreamCanvas>
        )}
        {fv !== 'live' && (
          <div className={s.stageMsg} data-testid="vision-msg">
            <strong>{FRAME_TEXT[fv].title}</strong>
            <span>{FRAME_TEXT[fv].body}</span>
            {l?.frame_error && live && <span className={s.errLine}>{l.frame_error}</span>}
          </div>
        )}
      </div>
      <p className={s.hint}>The streamer reports labels, not boxes, so the overlay is a label, not a bounding box.</p>
    </Card>
  )
}

/** Start, stop and refresh of the remote streamer process, its mode, and the log tail. All over SSH, all explicit. */
export function StreamerCard() {
  const { status } = useRobotStatus()
  const { data: settings } = useSettings()
  const mode = String(getPath(settings, 'robot.streamer.mode') ?? 'both') as 'json' | 'image' | 'both'
  const st = status?.streamer
  const configured = !!status?.configured
  const [busy, setBusy] = useState<StreamerAction | 'mode' | null>(null)
  const [res, setRes] = useState<{ ok: boolean; text: string } | null>(null)
  const working = busy != null || !!st?.busy

  const show = (r: Result<StreamerResult>) => setRes(r.ok ? { ok: r.data.ok, text: r.data.message } : { ok: false, text: r.message })
  const act = async (a: StreamerAction) => {
    setBusy(a)
    show(await streamerAction(a))
    setBusy(null)
  }
  const setMode = async (m: 'json' | 'image' | 'both') => {
    setBusy('mode')
    show(await setStreamerMode(m))
    setBusy(null)
  }
  const running = st?.running
  return (
    <Card className={s.card} data-testid="robot-streamer">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Streamer</h3>
        <span data-testid="streamer-state" data-running={String(running)}>
          <Badge variant="outline" dot={running === true}>
            {running === true ? 'Running' : running === false ? 'Stopped' : 'Unknown'}
          </Badge>
        </span>
      </header>
      <div className={s.row}>
        <Button size="sm" icon={<Play />} loading={busy === 'start'} disabled={!configured || working} onClick={() => void act('start')} data-testid="streamer-start">
          Start
        </Button>
        <Button size="sm" icon={<Square />} loading={busy === 'stop'} disabled={!configured || working} onClick={() => void act('stop')} data-testid="streamer-stop">
          Stop
        </Button>
        <Button size="sm" icon={<RefreshCw />} loading={busy === 'refresh'} disabled={!configured || working} onClick={() => void act('refresh')} data-testid="streamer-refresh">
          Refresh
        </Button>
        {st?.busy && busy == null && <span className={s.dim}>An SSH action is running…</span>}
      </div>
      <div className={s.modeRow}>
        <span className={s.dim}>Mode</span>
        <Segmented<'json' | 'image' | 'both'>
          size="sm"
          aria-label="Streamer mode"
          value={mode}
          onChange={(m) => void setMode(m)}
          options={[
            { value: 'json', label: 'JSON' },
            { value: 'image', label: 'Image' },
            { value: 'both', label: 'Both' },
          ]}
        />
      </div>
      {res && (
        <div className={res.ok ? s.note : s.err} role={res.ok ? 'status' : 'alert'} data-testid="streamer-result" data-ok={String(res.ok)}>
          {res.text || (res.ok ? 'Done.' : 'Failed.')}
        </div>
      )}
      {st?.log ? (
        <pre className={s.log} data-testid="streamer-log" tabIndex={0} aria-label="Streamer log tail">
          {st.log}
        </pre>
      ) : (
        <p className={s.hint}>No log yet. Refresh reads the tail of the streamer log from the robot.</p>
      )}
      <Section title="Start options" collapsible defaultOpen={false}>
        <RobotField path="robot.streamer.cam_idx" label="Camera" />
        <RobotField path="robot.streamer.resolution" label="Resolution" />
        <RobotField path="robot.streamer.fps" label="FPS" />
        <RobotField path="robot.streamer.use_v4l2" label="Use V4L2" />
      </Section>
    </Card>
  )
}
