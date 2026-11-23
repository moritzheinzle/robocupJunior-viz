import type { components } from '../../api/client'

export type RobotStatus = components['schemas']['RobotStatus']
export type LinkBase = components['schemas']['VisionLink'] | components['schemas']['CalibLink']
export type StreamerResult = components['schemas']['StreamerResult']
export type PowerAction = components['schemas']['PowerRequest']['action']
export type DeployTarget = components['schemas']['DeployRequest']['targets'][number]
export type CalibSetStatus = components['schemas']['CalibSetStatus']
export type Endpoint = 'vision' | 'calib'

export const ENDPOINTS: { id: Endpoint; label: string; what: string }[] = [
  { id: 'vision', label: 'Vision streamer', what: 'C++ streamer on the CM5: result telemetry and frames' },
  { id: 'calib', label: 'Calibration server', what: 'Pi camera server: frames, corners and status' },
]

// -- link state ---------------------------------------------------------------------------------------------------

export type LinkView = 'unconfigured' | 'connecting' | 'connected' | 'stale' | 'disconnected' | 'failed'

/** Seconds without a response after which a "connected" link is no longer live (the server uses the same 3 s). */
export const STALE_AFTER_S = 3

export const LINK_TEXT: Record<LinkView, string> = {
  unconfigured: 'Not set up',
  connecting: 'Connecting',
  connected: 'Connected',
  stale: 'Stale',
  disconnected: 'Disconnected',
  failed: 'Failed',
}

/**
 * The honest state of one endpoint. `serverNowMs` is the best estimate of the server clock now (the status carries its
 * own timestamp, the client adds the time since it arrived), so a link whose pushes stopped turns stale by itself.
 *  - unconfigured: no host.
 *  - disconnected: the user has not connected this endpoint (no poller).
 *  - connecting: polling, first answer pending.
 *  - connected: polling and the last answer is fresh.
 *  - stale: it was connected but nothing arrived for more than STALE_AFTER_S.
 *  - failed: polling, the robot does not answer (last error + retry shown by the caller).
 */
export function linkView(status: RobotStatus | undefined, ep: Endpoint, serverNowMs: number): LinkView {
  if (!status || !status.configured) return 'unconfigured'
  const l = status[ep]
  if (!l.polling) return 'disconnected'
  if (l.state === 'connected') {
    const age = l.last_seen_ms == null ? Infinity : (serverNowMs - l.last_seen_ms) / 1000
    return age > STALE_AFTER_S ? 'stale' : 'connected'
  }
  if (l.stale) return 'stale'
  if (l.state === 'connecting') return 'connecting'
  return l.failures > 0 || l.last_error ? 'failed' : 'connecting'
}

/** Seconds since the last answer, or null when there never was one. */
export function ageSeconds(l: LinkBase, serverNowMs: number): number | null {
  return l.last_seen_ms == null ? null : Math.max(0, (serverNowMs - l.last_seen_ms) / 1000)
}

export function formatAge(s: number | null): string {
  if (s == null) return 'never'
  if (s < 1) return 'just now'
  if (s < 60) return `${Math.round(s)} s ago`
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  return `${Math.floor(s / 3600)} h ago`
}

/** Live telemetry may only be shown while the link is connected and fresh. */
export const isLive = (v: LinkView): boolean => v === 'connected'

/** One line under the state badge. */
export function linkDetail(v: LinkView, l: LinkBase | undefined, serverNowMs: number): string {
  if (!l) return ''
  switch (v) {
    case 'unconfigured':
      return 'Enter the robot host to begin.'
    case 'disconnected':
      return l.last_seen_ms != null ? `Not polling. Last answer ${formatAge(ageSeconds(l, serverNowMs))}.` : 'Not connected. Nothing is contacted until you connect.'
    case 'connecting':
      return `Contacting ${l.host}:${l.port}…`
    case 'connected':
      return `${l.host}:${l.port}, answered ${formatAge(ageSeconds(l, serverNowMs))}`
    case 'stale':
      return `No answer for ${formatAge(ageSeconds(l, serverNowMs)).replace(' ago', '')}. Values shown are not live.`
    case 'failed':
      return `Cannot reach ${l.host}:${l.port}.${l.retry_in_s != null ? ` Retrying in ${Math.ceil(l.retry_in_s)} s.` : ''}`
  }
}

// -- the vision stream --------------------------------------------------------------------------------------------

export type FrameView = 'live' | 'json-only' | 'waiting' | 'old' | 'off'

/**
 * What the stream area should say. `mode` is the configured streamer mode; "json" means the streamer sends results only.
 * A canvas keeps its last frame, so an old frame is reported rather than shown as live.
 */
export function frameView(view: LinkView, l: LinkBase | undefined, mode: string, serverNowMs: number): FrameView {
  if (view !== 'connected' || !l) return 'off'
  if (mode === 'json') return 'json-only'
  if (l.last_frame_ms == null) return 'waiting'
  return (serverNowMs - l.last_frame_ms) / 1000 > STALE_AFTER_S ? 'old' : 'live'
}

// -- calibration: capture rules -----------------------------------------------------------------------------------

export const AUTO_MIN_GAP_MS = 1200
export const AUTO_MAX_GAP_MS = 6000
export const AUTO_POSE_PX = 12

/** Mean distance between the corners of two detections (same board, same order); Infinity when they do not compare. */
export function poseDelta(a: number[][] | null, b: number[][]): number {
  if (!a || a.length === 0 || a.length !== b.length) return Infinity
  let sum = 0
  for (let i = 0; i < a.length; i++) sum += Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1])
  return sum / a.length
}

export interface AutoInput {
  found: boolean
  corners: number[][]
  now: number
  lastAt: number
  lastCorners: number[][] | null
  busy: boolean
}

/**
 * Auto-capture takes a frame only when the board is found, no capture is in flight, the minimum gap passed, and either the
 * board moved (mean corner displacement) or a long interval elapsed. A still board does not fill the set with duplicates.
 */
export function shouldAutoCapture(i: AutoInput): boolean {
  if (!i.found || i.corners.length === 0 || i.busy) return false
  const since = i.now - i.lastAt
  if (since < AUTO_MIN_GAP_MS) return false
  return poseDelta(i.lastCorners, i.corners) >= AUTO_POSE_PX || since >= AUTO_MAX_GAP_MS
}

export interface CalibFrameMeta {
  found: boolean
  corners: number[][]
}

export function asCalibMeta(meta: unknown): CalibFrameMeta | null {
  const m = meta as { endpoint?: string; found?: boolean | null; corners?: unknown } | null
  if (!m || m.endpoint !== 'calib') return null
  return { found: m.found === true, corners: Array.isArray(m.corners) ? (m.corners as number[][]) : [] }
}

// -- deploy -------------------------------------------------------------------------------------------------------

export interface DeployStep {
  id: string
  target: string
  label: string
  status: 'pending' | 'running' | 'ok' | 'failed' | 'cancelled' | 'skipped'
  message: string
  duration_s: number | null
}

const STEP_STATUSES = ['pending', 'running', 'ok', 'failed', 'cancelled', 'skipped']

/** `summary.steps` of a deploy run (the server updates it after every step), tolerant of anything else. */
export function stepsOf(summary: unknown): DeployStep[] {
  const raw = (summary as { steps?: unknown } | null | undefined)?.steps
  if (!Array.isArray(raw)) return []
  return raw
    .filter((s): s is Record<string, unknown> => !!s && typeof s === 'object')
    .map((s) => ({
      id: String(s.id ?? ''),
      target: String(s.target ?? ''),
      label: String(s.label ?? s.id ?? ''),
      status: (STEP_STATUSES.includes(String(s.status)) ? s.status : 'pending') as DeployStep['status'],
      message: String(s.message ?? ''),
      duration_s: typeof s.duration_s === 'number' ? s.duration_s : null,
    }))
}

export const failedStep = (steps: DeployStep[]): DeployStep | null => steps.find((s) => s.status === 'failed') ?? null

export const STEP_TEXT: Record<DeployStep['status'], string> = { pending: 'waiting', running: 'running', ok: 'done', failed: 'failed', cancelled: 'cancelled', skipped: 'skipped' }

export const TARGETS: { id: DeployTarget; label: string; hint: string }[] = [
  { id: 'model', label: 'Model', hint: 'Copy an ONNX model and its labels to the robot' },
  { id: 'vision', label: 'Vision pipeline', hint: 'Export the tab as C++ and compile it on the robot' },
  { id: 'calib_server', label: 'Calibration server', hint: 'Install and start the camera calibration server' },
]

export interface DeployForm {
  targets: DeployTarget[]
  model: string
  tab: string
}

/** Why the deploy button is disabled, or null when the form can be sent. */
export function deployBlocker(f: DeployForm, configured: boolean): string | null {
  if (!configured) return 'Set the robot host on Overview first.'
  if (f.targets.length === 0) return 'Pick at least one target.'
  if (f.targets.includes('model') && !f.model) return 'Pick a model.'
  if (f.targets.includes('vision') && !f.tab) return 'Pick a vision tab.'
  return null
}

export function deployBody(f: DeployForm) {
  return {
    targets: f.targets,
    ...(f.targets.includes('model') ? { model: f.model } : {}),
    ...(f.targets.includes('vision') ? { tab: f.tab } : {}),
  }
}

// -- calibration result -------------------------------------------------------------------------------------------

export interface CalibResult {
  runId: string
  model: string
  rms: number
  fov: number
  used: number
  total: number
  applied: boolean
}

export function calibResult(run: { id: string; status: string; summary?: Record<string, unknown> } | null | undefined): CalibResult | null {
  if (!run || run.status !== 'succeeded') return null
  const s = run.summary ?? {}
  if (typeof s.rms_px !== 'number' || typeof s.fov_deg !== 'number') return null
  return { runId: run.id, model: String(s.model ?? ''), rms: s.rms_px, fov: s.fov_deg, used: Number(s.used ?? 0), total: Number(s.total ?? 0), applied: s.applied_at != null }
}

export const LENS_FIELDS = ['fov_deg', 'k1', 'k2', 'k3', 'k4', 'cx_norm', 'cy_norm', 'fx_norm', 'fy_norm', 'aspect_ratio'] as const
export type LensField = (typeof LENS_FIELDS)[number]
export type Lens = Record<LensField, number>

export interface LensRow {
  field: LensField
  before: number
  after: number
  changed: boolean
}

export function lensRows(before: Partial<Lens> | undefined, after: Partial<Lens> | undefined, fields: readonly LensField[] = LENS_FIELDS): LensRow[] {
  if (!before || !after) return []
  return fields
    .filter((f) => typeof before[f] === 'number' && typeof after[f] === 'number')
    .map((f) => ({ field: f, before: before[f] as number, after: after[f] as number, changed: Math.abs((before[f] as number) - (after[f] as number)) > 1e-9 }))
}

/** The lens values a `calibration.json` fixes directly (the server derives the normalised centre and focal terms on apply). */
export function lensFromArtifact(art: unknown): Partial<Lens> | undefined {
  const a = art as { fov_deg?: unknown; D?: unknown } | null
  if (!a || typeof a.fov_deg !== 'number' || !Array.isArray(a.D) || a.D.length < 4) return undefined
  const [k1, k2, k3, k4] = a.D as number[]
  return { fov_deg: a.fov_deg, k1, k2, k3, k4 }
}

export const formatLens = (n: number): string => (Math.abs(n) >= 10 ? n.toFixed(2) : n.toFixed(4))

// -- power --------------------------------------------------------------------------------------------------------

export const POWER: Record<PowerAction, { label: string; title: string; effect: string; destructive: boolean }> = {
  reboot: { label: 'Reboot', title: 'Reboot the robot', effect: 'The robot restarts and is unreachable for about a minute. A running mission stops.', destructive: true },
  shutdown: { label: 'Shut down', title: 'Shut down the robot', effect: 'The robot powers off and cannot be reached again until someone switches it on.', destructive: true },
  restart_stream: { label: 'Restart stream', title: 'Restart the vision stream', effect: 'The streamer process is restarted. Telemetry and frames pause for a few seconds.', destructive: false },
}

// -- errors -------------------------------------------------------------------------------------------------------

/** A readable message for a FastAPI error body (string detail, 422 list, or a fallback). */
export function errText(err: unknown, fallback: string): string {
  const detail = (err as { detail?: unknown } | null)?.detail ?? err
  if (typeof detail === 'string' && detail) return detail
  if (Array.isArray(detail)) {
    const m = detail
      .map((d) => {
        const e = d as { loc?: unknown[]; msg?: string }
        const where = (e.loc ?? []).filter((l) => l !== 'body' && l !== 'robot' && l !== 'connection').join('.')
        return where ? `${where}: ${e.msg ?? ''}` : (e.msg ?? '')
      })
      .filter(Boolean)
      .join('; ')
    if (m) return m
  }
  return fallback
}
