import { Activity, Square } from 'lucide-react'
import { Badge, Button, cx, Progress } from '../../ds'
import { STAGE_HELP, STAGE_LABEL, STAGE_ORDER, stageTone, victimJump, type Cam, type FrameDetail, type FrameList, type StageStatus, type VictimRow } from './debugModel'
import s from './EvalDebug.module.css'

interface Props {
  list: FrameList
  detail: FrameDetail | undefined
  job: { state: string; progress: number | null; text: string } | null
  starting: boolean
  onDiagnose: () => void
  onCancel: () => void
  onJump: (frame: number, cam?: Cam) => void
  error: string | null
}

const GLYPH: Record<StageStatus, string> = { pass: 'ok', fail: 'x', 'n/a': 'n/a', skipped: '-' }

function Chips({ stages }: { stages: Record<string, StageStatus> }) {
  return (
    <span className={s.chips} aria-label="Stages in the best frame">
      {STAGE_ORDER.map((k) => (
        <span key={k} className={cx(s.stage, s[`stage_${(stages[k] ?? 'skipped').replace('/', '')}`])} title={`${STAGE_LABEL[k === 'contour' ? 'no_contour' : k]}: ${stages[k] ?? 'not reached'}`}>
          {k.replace('_', ' ')} {GLYPH[stages[k] ?? 'skipped']}
        </span>
      ))}
    </span>
  )
}

function Row({ v, here, onJump }: { v: VictimRow; here: FrameDetail['victims'][number] | undefined; onJump: Props['onJump'] }) {
  const jump = victimJump(v)
  const tone = stageTone(v.stage)
  return (
    <li className={s.victim} data-testid={`debug-victim-${v.index}`} data-stage={v.stage ?? 'pending'}>
      <button type="button" className={s.victimBtn} disabled={!jump} onClick={() => jump && onJump(jump.frame, jump.cam)} title={jump ? `Jump to frame ${jump.frame} (${jump.cam})` : 'Never visible'}>
        <span className={s.victimTop}>
          <span className={s.victimLabel}>#{v.index} {v.label}</span>
          <Badge variant={v.status === 'MATCH' ? 'outline' : 'neutral'}>{v.status}</Badge>
          {v.stage ? (
            <span title={STAGE_HELP[v.stage]}><Badge variant={tone === 'bad' ? 'danger' : 'outline'} dot>{STAGE_LABEL[v.stage]}</Badge></span>
          ) : (
            <span className={s.dim}>not diagnosed</span>
          )}
        </span>
        <span className={s.victimSub}>
          {v.visible_frames} visible frame{v.visible_frames === 1 ? '' : 's'}
          {here && ` · here: ${here.detected ? 'detected' : (here.failed ?? 'no stage fails').replace('_', ' ')}`}
        </span>
        {v.stage && v.visible_frames > 0 && <Chips stages={v.stages} />}
        {v.detail && <span className={s.victimDetail}>{v.detail}</span>}
      </button>
    </li>
  )
}

/** Ground-truth victims with the stage where each was lost; clicking one jumps to its best frame. */
export function DebugVictims({ list, detail, job, starting, onDiagnose, onCancel, onJump, error }: Props) {
  const running = job != null && (job.state === 'queued' || job.state === 'running')
  const here = new Map((detail?.victims ?? []).map((x) => [x.victim, x]))
  return (
    <div className={s.victims} data-testid="debug-victims">
      <div className={s.listHead}>
        <span>Victims</span>
        {running ? (
          <Button size="sm" icon={<Square />} onClick={onCancel} data-testid="debug-diagnose-cancel">Cancel</Button>
        ) : (
          <Button size="sm" icon={<Activity />} loading={starting} onClick={onDiagnose} data-testid="debug-diagnose">
            {list.diagnosis === 'ready' ? 'Re-run diagnosis' : list.diagnosis === 'stale' ? 'Diagnose (stale)' : 'Diagnose run'}
          </Button>
        )}
      </div>
      {running && <Progress value={job.progress} label="Diagnosis progress" />}
      {running && <p className={s.dim}>{job.state === 'queued' ? 'Queued behind another scene job' : job.text || 'Starting'}</p>}
      {job?.state === 'failed' && <p role="alert" className={s.err}>The diagnosis failed.</p>}
      {job?.state === 'cancelled' && <p className={s.dim}>Diagnosis cancelled.</p>}
      {error && <p role="alert" className={s.err}>{error}</p>}
      <ul className={s.victimList}>
        {list.victims.map((v) => (
          <Row key={v.index} v={v} here={here.get(v.index)} onJump={onJump} />
        ))}
      </ul>
      {!list.victims.length && <p className={s.dim}>This maze has no victims.</p>}
      {list.false_positives.length > 0 && (
        <>
          <div className={s.listHead}><span>False positives</span></div>
          <ul className={s.victimList}>
            {list.false_positives.map((f, i) => (
              <li key={i} className={s.victim}>
                <button type="button" className={s.victimBtn} disabled={f.frame == null} onClick={() => f.frame != null && onJump(f.frame)} title="Jump to the frame the eval reported it">
                  <span className={s.victimTop}><span className={s.victimLabel}>{f.detected}</span><Badge variant="danger">FALSE_POS</Badge></span>
                  <span className={s.victimSub}>t = {f.t.toFixed(2)} s{f.frame != null ? ` · frame ${f.frame}` : ''}</span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  )
}
