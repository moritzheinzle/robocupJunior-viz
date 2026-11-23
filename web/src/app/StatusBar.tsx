import type { components } from '../api/client'
import { useDrive } from '../features/drive/driveStore'
import { JobsTray } from '../features/jobs/JobsTray'
import { cx } from '../ds'
import { formatMs } from '../lib/format'
import { useConnection } from '../ws/socket'
import { useTopic } from '../ws/topics'
import { slotRef } from './slots'
import { useUi } from './uiStore'
import s from './StatusBar.module.css'

type ArenaState = components['schemas']['ArenaState']

const LABEL = { open: 'Connected', connecting: 'Connecting…', reconnecting: 'Reconnecting…' } as const

export function StatusBar() {
  const state = useConnection((c) => c.state)
  const rtt = useConnection((c) => c.rtt)
  const rxFps = useConnection((c) => c.fps)
  const simFps = useTopic<ArenaState, number | undefined>('arena.state', (st) => st?.fps)
  const perf = useTopic<ArenaState, ArenaState['perf'] | undefined>('arena.state', (st) => st?.perf)
  const driveOn = useDrive((d) => d.on)
  const ok = state === 'open'

  const totalMs = perf ? perf.render_ms + perf.readback_ms + perf.encode_ms : 0
  const perfTitle = perf
    ? `Pipeline frame time — Render: ${perf.render_ms.toFixed(1)} ms · Readback: ${perf.readback_ms.toFixed(1)} ms · Encode: ${perf.encode_ms.toFixed(1)} ms`
    : 'Pipeline frame time (render + readback + encode)'
  const fpsTitle =
    simFps != null
      ? `Received: ${rxFps} fps · Engine: ${simFps} fps`
      : 'Frames per second received'

  return (
    <footer className={s.bar}>
      <div className={cx(s.conn, !ok && s.lost)} role="status" data-testid="conn-status">
        <span className={cx(s.dot, ok ? s.dotOk : s.dotLost)} aria-hidden />
        {LABEL[state]}
      </div>
      <div className={s.slot} ref={slotRef('status')} />
      <JobsTray />
      <button
        type="button"
        className={cx(s.metric, 'tnum')}
        onClick={() => useDrive.getState().toggle()}
        title="Global WASD drive mode across all sections (hotkey: `)"
        data-testid="status-drive"
        style={{
          background: 'none',
          border: 'none',
          color: driveOn ? 'var(--text)' : 'inherit',
          fontWeight: driveOn ? 600 : 400,
          cursor: 'pointer',
        }}
      >
        WASD {driveOn ? 'ON' : 'OFF'}
      </button>
      <button
        type="button"
        className={cx(s.metric, 'tnum')}
        onClick={() => useUi.getState().setStatsOpen(true)}
        title={`${perfTitle} — click for full backend stats`}
        data-testid="perf-frame-ms"
        style={{ background: 'none', border: 'none', color: 'inherit', cursor: 'pointer' }}
      >
        {ok && perf ? `${totalMs.toFixed(1)} ms` : '–'}
      </button>
      <button
        type="button"
        className={cx(s.metric, 'tnum')}
        onClick={() => useUi.getState().setStatsOpen(true)}
        title={`${fpsTitle} — click for full backend stats`}
        data-testid="perf-fps"
        style={{ background: 'none', border: 'none', color: 'inherit', cursor: 'pointer' }}
      >
        {ok ? (simFps ? `${rxFps}/${simFps}` : rxFps) : '–'} fps
      </button>
      <div className={cx(s.metric, 'tnum')} title="Ping round trip">
        {ok ? formatMs(rtt) : '–'}
      </div>
    </footer>
  )
}
