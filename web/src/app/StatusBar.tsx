import { JobsTray } from '../features/jobs/JobsTray'
import { cx } from '../ds'
import { formatMs } from '../lib/format'
import { useConnection } from '../ws/socket'
import { slotRef } from './slots'
import s from './StatusBar.module.css'

const LABEL = { open: 'Connected', connecting: 'Connecting…', reconnecting: 'Reconnecting…' } as const

export function StatusBar() {
  const state = useConnection((c) => c.state)
  const rtt = useConnection((c) => c.rtt)
  const fps = useConnection((c) => c.fps)
  const ok = state === 'open'
  return (
    <footer className={s.bar}>
      <div className={cx(s.conn, !ok && s.lost)} role="status" data-testid="conn-status">
        <span className={cx(s.dot, ok ? s.dotOk : s.dotLost)} aria-hidden />
        {LABEL[state]}
      </div>
      <div className={s.slot} ref={slotRef('status')} />
      <JobsTray />
      <div className={cx(s.metric, 'tnum')} title="Frames per second received">
        {ok ? fps : '–'} fps
      </div>
      <div className={cx(s.metric, 'tnum')} title="Ping round trip">
        {ok ? formatMs(rtt) : '–'}
      </div>
    </footer>
  )
}
