import { cx, debugOverlay, Spinner, useTheme } from '../../ds'
import { frameImageUrl, formatTime, type Cam, type FrameDetail } from './debugModel'
import s from './EvalDebug.module.css'

export interface Layers {
  gt: boolean
  roi: boolean
  candidates: boolean
}

interface Props {
  runId: string
  combo: string
  frame: number
  cam: Cam
  detail: FrameDetail | undefined
  layers: Layers
  size: { width: number; height: number }
  pending: boolean
}

/** The re-rendered camera frame with ground-truth, ROI and rejected-contour boxes. All boxes are raw-frame pixels. */
export function DebugFrameView({ runId, combo, frame, cam, detail, layers, size, pending }: Props) {
  const col = debugOverlay[useTheme()]
  // while the next frame loads the previous one stays on screen, image and overlays together
  const shown = detail ? { frame: detail.frame, cam: detail.cam } : { frame, cam }
  const w = detail?.width ?? size.width
  const h = detail?.height ?? size.height
  const box = (b: readonly number[]) => ({ x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1] })
  return (
    <div className={s.frameBox} style={{ aspectRatio: `${w} / ${h}` }} data-testid="debug-frame" data-frame={detail?.frame}>
      {detail && <img className={s.frameImg} src={frameImageUrl(runId, combo, shown.frame, shown.cam)} alt={`${shown.cam} camera, frame ${shown.frame}`} />}
      {detail && (
        <svg className={s.overlay} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="xMidYMid meet" aria-hidden>
          {layers.candidates &&
            detail.candidates.map((c, i) => (
              <rect key={`c${i}`} {...box(c.src_bbox)} className={s.box} stroke={col.candidate} strokeDasharray="4 3" opacity={c.rejected ? 0.9 : 0.35}>
                <title>{c.rejected ?? 'kept by the ellipse filter'}</title>
              </rect>
            ))}
          {layers.roi &&
            detail.rois.map((r) => (
              <g key={`r${r.index}`}>
                <rect {...box(r.src_bbox)} className={s.box} stroke={col.roi} />
                <text x={r.src_bbox[0] + 2} y={r.src_bbox[1] - 3} className={s.tag} fill={col.roi}>ROI {r.index}</text>
              </g>
            ))}
          {layers.gt &&
            detail.gt.map((g) =>
              g.box ? (
                <g key={`g${g.victim}`}>
                  <rect {...box(g.box)} className={cx(s.box, s.boxGt)} stroke={col.gt} />
                  <text x={g.box[0] + 2} y={g.box[3] + 13} className={s.tag} fill={col.gt}>GT {g.victim} {g.label}</text>
                </g>
              ) : null,
            )}
        </svg>
      )}
      {pending && (
        <div className={s.frameBusy} role="status">
          <Spinner size={16} label="Rendering frame" />
        </div>
      )}
      {detail && (
        <div className={s.frameInfo}>
          <span>#{detail.frame} · {formatTime(detail.t)} · tile {detail.tile.join(',')}</span>
          <span>{detail.detection ? `${detail.detection.label} ${(detail.detection.conf * 100).toFixed(0)}%` : 'no detection'}</span>
        </div>
      )}
    </div>
  )
}
