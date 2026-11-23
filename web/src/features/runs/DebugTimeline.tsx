import { ChevronsLeft, ChevronsRight, Pause, Play, StepBack, StepForward } from 'lucide-react'
import { useMemo } from 'react'
import { cx, IconButton } from '../../ds'
import { clampFrame, formatTime, markerBuckets, nextMarked, type Cam, type FrameRow } from './debugModel'
import s from './EvalDebug.module.css'

interface Props {
  frames: FrameRow[]
  cam: Cam
  frame: number
  playing: boolean
  onFrame: (i: number) => void
  onPlaying: (p: boolean) => void
}

/** Scrubber with step and play controls; the strip above it marks frames where a victim is visible or was detected. */
export function DebugTimeline({ frames, cam, frame, playing, onFrame, onPlaying }: Props) {
  const n = frames.length
  const buckets = useMemo(() => markerBuckets(frames, cam), [frames, cam])
  const jump = (dir: 1 | -1) => {
    const i = nextMarked(frames, frame, dir, cam)
    if (i != null) onFrame(i)
  }
  return (
    <div className={s.timeline} data-testid="debug-timeline">
      <div className={s.controls}>
        <IconButton label="Previous marked frame" size="sm" onClick={() => jump(-1)} disabled={nextMarked(frames, frame, -1, cam) == null} icon={<ChevronsLeft />} />
        <IconButton label="Step back" size="sm" onClick={() => onFrame(clampFrame(frame - 1, n))} disabled={frame <= 0} icon={<StepBack />} />
        <IconButton label={playing ? 'Pause' : 'Play'} size="sm" onClick={() => onPlaying(!playing)} data-testid="debug-play" icon={playing ? <Pause /> : <Play />} />
        <IconButton label="Step forward" size="sm" onClick={() => onFrame(clampFrame(frame + 1, n))} disabled={frame >= n - 1} icon={<StepForward />} />
        <IconButton label="Next marked frame" size="sm" onClick={() => jump(1)} disabled={nextMarked(frames, frame, 1, cam) == null} icon={<ChevronsRight />} />
        <span className={s.grow} />
        <span className={s.mono} data-testid="debug-frame-label">
          {frame + 1} / {n} · {formatTime(frames[frame]?.t ?? 0)}
        </span>
      </div>
      <div className={s.markers} aria-hidden>
        {buckets.map((b) =>
          b.kind === 'none' ? null : (
            <span key={b.start} className={cx(s.mark, b.kind === 'detected' ? s.markDet : s.markVis)} style={{ left: `${(b.start / n) * 100}%`, width: `${Math.max(0.3, ((b.end - b.start + 1) / n) * 100)}%` }} />
          ),
        )}
        <span className={s.cursor} style={{ left: `${(frame / Math.max(1, n - 1)) * 100}%` }} />
      </div>
      <input
        type="range"
        className={s.range}
        min={0}
        max={Math.max(0, n - 1)}
        step={1}
        value={frame}
        aria-label="Frame"
        onChange={(e) => onFrame(clampFrame(Number(e.target.value), n))}
        data-testid="debug-scrubber"
      />
      <div className={s.legend}>
        <span><i className={cx(s.swatch, s.markVis)} /> victim visible</span>
        <span><i className={cx(s.swatch, s.markDet)} /> detected by the eval</span>
      </div>
    </div>
  )
}
