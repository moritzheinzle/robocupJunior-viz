import { describe, expect, it } from 'vitest'
import {
  AUTO_MAX_GAP_MS,
  AUTO_MIN_GAP_MS,
  asCalibMeta,
  calibResult,
  deployBlocker,
  deployBody,
  errText,
  failedStep,
  frameView,
  linkView,
  lensFromArtifact,
  lensRows,
  poseDelta,
  shouldAutoCapture,
  stepsOf,
  type RobotStatus,
} from './model'

const link = (o: Partial<RobotStatus['vision']> = {}): RobotStatus['vision'] & RobotStatus['calib'] => ({ state: 'disconnected', polling: false, host: '127.0.0.1', port: 8090, last_error: '', failures: 0, stale: false, frames: 0, frame_error: '', ...o }) as RobotStatus['vision'] & RobotStatus['calib']
const status = (vision: Partial<RobotStatus['vision']> = {}, configured = true): RobotStatus => ({ configured, host: configured ? '127.0.0.1' : '', server_time_ms: 100_000, vision: link(vision), calib: link({ port: 8766 }), streamer: { busy: false, log: '', message: '' } })

describe('linkView', () => {
  it('is unconfigured without a host, whatever the link says', () => {
    expect(linkView(status({ polling: true, state: 'connected', last_seen_ms: 100_000 }, false), 'vision', 100_000)).toBe('unconfigured')
    expect(linkView(undefined, 'vision', 0)).toBe('unconfigured')
  })
  it('is disconnected until the user connects (no poller)', () => {
    expect(linkView(status(), 'vision', 100_000)).toBe('disconnected')
  })
  it('walks connecting, connected, stale, failed', () => {
    expect(linkView(status({ polling: true, state: 'connecting' }), 'vision', 100_000)).toBe('connecting')
    expect(linkView(status({ polling: true, state: 'connected', last_seen_ms: 99_000 }), 'vision', 100_000)).toBe('connected')
    expect(linkView(status({ polling: true, state: 'disconnected', stale: true, last_seen_ms: 90_000 }), 'vision', 100_000)).toBe('stale')
    expect(linkView(status({ polling: true, state: 'disconnected', failures: 2, last_error: 'refused' }), 'vision', 100_000)).toBe('failed')
  })
  it('turns a silent "connected" link stale by the clock alone', () => {
    const st = status({ polling: true, state: 'connected', last_seen_ms: 99_000 })
    expect(linkView(st, 'vision', 101_500)).toBe('connected')
    expect(linkView(st, 'vision', 104_000)).toBe('stale')
    // a link that never answered cannot be live
    expect(linkView(status({ polling: true, state: 'connected' }), 'vision', 100_000)).toBe('stale')
  })
})

describe('frameView', () => {
  const live = link({ polling: true, state: 'connected', last_seen_ms: 99_500, last_frame_ms: 99_500, frames: 3 })
  it('says nothing is live unless connected', () => {
    expect(frameView('failed', live, 'both', 100_000)).toBe('off')
  })
  it('names JSON-only, waiting, old and live', () => {
    expect(frameView('connected', live, 'json', 100_000)).toBe('json-only')
    expect(frameView('connected', { ...live, last_frame_ms: undefined }, 'both', 100_000)).toBe('waiting')
    expect(frameView('connected', live, 'both', 110_000)).toBe('old')
    expect(frameView('connected', live, 'both', 100_000)).toBe('live')
  })
})

describe('auto-capture', () => {
  const grid = (dx: number) => Array.from({ length: 6 }, (_, i) => [10 * i + dx, 20])
  const base = { found: true, corners: grid(0), now: 100_000, lastAt: 90_000, lastCorners: grid(0), busy: false }
  it('never captures without found corners or while a capture is in flight', () => {
    expect(shouldAutoCapture({ ...base, found: false })).toBe(false)
    expect(shouldAutoCapture({ ...base, corners: [] })).toBe(false)
    expect(shouldAutoCapture({ ...base, busy: true, lastCorners: grid(50) })).toBe(false)
  })
  it('waits the minimum gap even when the pose changed', () => {
    expect(shouldAutoCapture({ ...base, lastAt: 100_000 - AUTO_MIN_GAP_MS + 1, lastCorners: grid(50) })).toBe(false)
  })
  it('captures a changed pose, not a still board, until the long interval', () => {
    expect(shouldAutoCapture({ ...base, lastAt: 98_000, lastCorners: grid(0) })).toBe(false)
    expect(shouldAutoCapture({ ...base, lastAt: 98_000, lastCorners: grid(40) })).toBe(true)
    expect(shouldAutoCapture({ ...base, lastAt: 100_000 - AUTO_MAX_GAP_MS, lastCorners: grid(0) })).toBe(true)
  })
  it('takes the first view at once', () => {
    expect(shouldAutoCapture({ ...base, lastAt: 0, lastCorners: null })).toBe(true)
  })
  it('compares detections only with the same corner count', () => {
    expect(poseDelta(grid(0), grid(3).slice(1))).toBe(Infinity)
    expect(poseDelta(grid(0), grid(3))).toBeCloseTo(3)
  })
  it('reads the calib frame meta defensively', () => {
    expect(asCalibMeta({ endpoint: 'calib', found: true, corners: [[1, 2]] })).toEqual({ found: true, corners: [[1, 2]] })
    expect(asCalibMeta({ endpoint: 'vision' })).toBeNull()
    expect(asCalibMeta(null)).toBeNull()
    expect(asCalibMeta({ endpoint: 'calib', found: null })).toEqual({ found: false, corners: [] })
  })
})

describe('deploy', () => {
  it('parses the steps of a run summary and names the failed one', () => {
    const steps = stepsOf({ steps: [{ id: 'a', target: 'model', label: 'Copy model', status: 'ok', duration_s: 1.5 }, { id: 'b', target: 'vision', label: 'Compile', status: 'failed', message: 'g++ error' }, { id: 'c', status: 'weird' }] })
    expect(steps.map((s) => s.status)).toEqual(['ok', 'failed', 'pending'])
    expect(failedStep(steps)?.label).toBe('Compile')
    expect(stepsOf(undefined)).toEqual([])
    expect(stepsOf({ steps: 'no' })).toEqual([])
  })
  it('blocks the button with a reason and builds the minimal body', () => {
    expect(deployBlocker({ targets: ['model'], model: 'm', tab: '' }, false)).toMatch(/host/)
    expect(deployBlocker({ targets: [], model: '', tab: '' }, true)).toMatch(/target/)
    expect(deployBlocker({ targets: ['model'], model: '', tab: '' }, true)).toMatch(/model/)
    expect(deployBlocker({ targets: ['vision'], model: '', tab: '' }, true)).toMatch(/tab/)
    expect(deployBlocker({ targets: ['calib_server'], model: '', tab: '' }, true)).toBeNull()
    expect(deployBody({ targets: ['vision', 'calib_server'], model: 'x', tab: 't1' })).toEqual({ targets: ['vision', 'calib_server'], tab: 't1' })
    expect(deployBody({ targets: ['model'], model: 'run:1', tab: 't1' })).toEqual({ targets: ['model'], model: 'run:1' })
  })
})

describe('calibration result', () => {
  it('needs a succeeded run with rms and fov', () => {
    expect(calibResult({ id: 'r', status: 'running', summary: { rms_px: 1, fov_deg: 2 } })).toBeNull()
    expect(calibResult({ id: 'r', status: 'succeeded', summary: {} })).toBeNull()
    expect(calibResult({ id: 'r', status: 'succeeded', summary: { rms_px: 0.4, fov_deg: 93, used: 10, total: 12, model: 'fisheye', applied_at: 5 } })).toMatchObject({ runId: 'r', rms: 0.4, fov: 93, used: 10, total: 12, applied: true })
  })
  it('lays out before and after and marks what changed', () => {
    const rows = lensRows({ fov_deg: 160, k1: -0.04, k2: 0.01 }, { fov_deg: 93, k1: -0.04, k2: 0.02 }, ['fov_deg', 'k1', 'k2'])
    expect(rows.map((r) => [r.field, r.changed])).toEqual([['fov_deg', true], ['k1', false], ['k2', true]])
    expect(lensRows(undefined, { fov_deg: 1 })).toEqual([])
  })
  it('reads the directly known lens values from calibration.json', () => {
    expect(lensFromArtifact({ fov_deg: 93, D: [1, 2, 3, 4] })).toEqual({ fov_deg: 93, k1: 1, k2: 2, k3: 3, k4: 4 })
    expect(lensFromArtifact({ fov_deg: 93 })).toBeUndefined()
  })
})

describe('errText', () => {
  it('reads strings and 422 lists, else the fallback', () => {
    expect(errText({ detail: 'no host' }, 'x')).toBe('no host')
    expect(errText({ detail: [{ loc: ['body', 'robot', 'connection', 'host'], msg: 'bad host' }] }, 'x')).toBe('host: bad host')
    expect(errText(undefined, 'fallback')).toBe('fallback')
  })
})
