import type { components } from '../../api/schema'

export type Cam = components['schemas']['FrameDetail']['cam']
export type FrameList = components['schemas']['FrameList']
export type FrameRow = components['schemas']['FrameRow']
export type FrameDetail = components['schemas']['FrameDetail']
export type VictimRow = components['schemas']['VictimRow']
export type LostStage = NonNullable<components['schemas']['VictimRow']['stage']>
export type StageStatus = components['schemas']['VictimRow']['stages'][string]
export type DebugInfo = components['schemas']['DebugInfo']

/** Per-frame stages in pipeline order, as the server reports them in `VictimRow.stages`. */
export const STAGE_ORDER = ['contour', 'shape_gate', 'classifier', 'ring_decode'] as const

export const STAGE_LABEL: Record<LostStage, string> = {
  not_visible: 'Not visible',
  no_contour: 'No contour',
  shape_gate: 'Shape gate',
  classifier: 'Classifier',
  ring_decode: 'Ring decode',
  signal_gate: 'Signal gate',
  reported: 'Reported',
  'n/a': 'n/a',
}

export const STAGE_HELP: Record<LostStage, string> = {
  not_visible: 'Never inside the camera range of the ground-truth box.',
  no_contour: 'Visible, but no contour near the ground-truth box.',
  shape_gate: 'A contour existed there, but the ellipse filter rejected it.',
  classifier: 'The ROI matched, but the classifier rejected it or answered wrong.',
  ring_decode: 'Cognitive rings were decoded wrong or not at all.',
  signal_gate: 'Detected in single frames, but the signal/mapping logic never reported it.',
  reported: 'Reported by the eval.',
  'n/a': 'This graph has no stage that explains the miss.',
}

/** `reported` is the only good outcome; stages the graph does not have are neutral. */
export function stageTone(stage: LostStage | null | undefined): 'good' | 'bad' | 'neutral' {
  if (!stage || stage === 'n/a' || stage === 'not_visible') return 'neutral'
  return stage === 'reported' ? 'good' : 'bad'
}

export type MarkerKind = 'none' | 'visible' | 'detected'

/** What the timeline shows for one frame on one camera: detected beats visible. */
export function markerKind(f: FrameRow, cam: Cam): MarkerKind {
  if (f.detection && f.cam === cam) return 'detected'
  if ((cam === 'left' ? f.visible_left : f.visible_right).length) return 'visible'
  return 'none'
}

export interface Bucket {
  start: number
  end: number
  kind: MarkerKind
}

/** Squash the frames into at most `max` buckets (strongest marker wins) so a long run stays drawable. */
export function markerBuckets(frames: FrameRow[], cam: Cam, max = 240): Bucket[] {
  const n = frames.length
  if (!n) return []
  const size = Math.max(1, Math.ceil(n / max))
  const out: Bucket[] = []
  for (let s = 0; s < n; s += size) {
    const end = Math.min(n - 1, s + size - 1)
    let kind: MarkerKind = 'none'
    for (let i = s; i <= end; i++) {
      const k = markerKind(frames[i], cam)
      if (k === 'detected') {
        kind = k
        break
      }
      if (k === 'visible') kind = k
    }
    out.push({ start: s, end, kind })
  }
  return out
}

export const clampFrame = (i: number, n: number): number => Math.min(Math.max(0, n - 1), Math.max(0, Math.round(i)))

/** The next (dir 1) or previous (dir -1) frame with a marker on `cam`; null when there is none. */
export function nextMarked(frames: FrameRow[], from: number, dir: 1 | -1, cam: Cam, only: MarkerKind | 'any' = 'any'): number | null {
  for (let i = from + dir; i >= 0 && i < frames.length; i += dir) {
    const k = markerKind(frames[i], cam)
    if (only === 'any' ? k !== 'none' : k === only) return i
  }
  return null
}

/** One play tick: the next frame, or null at the end (playback stops there). */
export const playNext = (i: number, n: number): number | null => (i + 1 < n ? i + 1 : null)

/** Where clicking a victim goes: its best frame and camera, or null when it was never visible. */
export function victimJump(v: VictimRow): { frame: number; cam: Cam } | null {
  if (v.best_frame == null || v.best_cam == null) return null
  return { frame: v.best_frame, cam: v.best_cam }
}

/** The selectable view of the victims: the ones visible in this frame on this camera first. */
export const visibleIn = (f: FrameRow | undefined, cam: Cam): number[] => (!f ? [] : cam === 'left' ? f.visible_left : f.visible_right)

export type DebugErrorKind = 'busy' | 'nodata' | 'missing' | 'error'

/** Classify a failed debug call: 409 means a scene job holds the GL scene, 404 with the recorded message means no debug data. */
export function debugErrorKind(status: number, message: string): DebugErrorKind {
  if (status === 409) return 'busy'
  if (status === 404) return /debug data|re-run the eval/i.test(message) ? 'nodata' : 'missing'
  return 'error'
}

export const frameImageUrl = (runId: string, combo: string, frame: number, cam: Cam, node?: number | null): string => {
  const q = new URLSearchParams({ cam, ...(node != null ? { node: String(node) } : {}) })
  return `/api/runs/${encodeURIComponent(runId)}/debug/${encodeURIComponent(combo)}/frames/${frame}/image?${q}`
}

/** Short summary of a victim's per-frame stage chips: `contour ok, shape fail, ...` for tooltips and tests. */
export function stageSummary(stages: Record<string, StageStatus>): string {
  return STAGE_ORDER.filter((s) => stages[s] != null).map((s) => `${s} ${stages[s]}`).join(', ')
}

export const formatTime = (t: number): string => `${t.toFixed(2)} s`
