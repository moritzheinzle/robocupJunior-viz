import { ChevronDown, Plug, Unplug } from 'lucide-react'
import { useEffect, useState } from 'react'
import { getPath, useSettings } from '../../api/queries/settings'
import { Badge, Button, Card, NumberField, PropRow, cx } from '../../ds'
import { connectLink, disconnectLink, patchConnection, useRobotStatus, type Result } from './api'
import { ENDPOINTS, LINK_TEXT, isLive, linkDetail, linkView, formatAge, ageSeconds, type Endpoint, type LinkView } from './model'
import s from './Robot.module.css'

interface Draft {
  host: string
  ssh_user: string
  vision_port: number
  calib_port: number
  vision_dir: string
  calib_dir: string
  models_dir: string
}

const FIELDS = ['host', 'ssh_user', 'vision_port', 'calib_port', 'vision_dir', 'calib_dir', 'models_dir'] as const

function fromSettings(settings: unknown): Draft {
  const g = (k: string) => getPath(settings, `robot.connection.${k}`)
  return {
    host: String(g('host') ?? ''),
    ssh_user: String(g('ssh_user') ?? ''),
    vision_port: Number(g('vision_port') ?? 8090),
    calib_port: Number(g('calib_port') ?? 8766),
    vision_dir: String(g('vision_dir') ?? ''),
    calib_dir: String(g('calib_dir') ?? ''),
    models_dir: String(g('models_dir') ?? ''),
  }
}

const VIEW_VARIANT: Record<LinkView, 'neutral' | 'outline' | 'danger'> = {
  unconfigured: 'outline',
  connecting: 'neutral',
  connected: 'neutral',
  stale: 'outline',
  disconnected: 'outline',
  failed: 'danger',
}

export function StateBadge({ view, testId }: { view: LinkView; testId?: string }) {
  return (
    <span data-testid={testId} data-state={view}>
      <Badge variant={VIEW_VARIANT[view]} dot={view === 'connected' || view === 'connecting'}>
        {LINK_TEXT[view]}
      </Badge>
    </span>
  )
}

/**
 * The single robot host (`robot.connection`). Saving only stores the values; connecting is a separate, explicit action per endpoint.
 * Changing the host or a port while an endpoint is polling disconnects it first, so nothing starts talking to the new target on its own.
 */
export function ConnectionCard({ setup }: { setup: boolean }) {
  const { data: settings } = useSettings()
  const { status } = useRobotStatus()
  const saved = fromSettings(settings)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [err, setErr] = useState('')
  const [note, setNote] = useState('')
  const [open, setOpen] = useState(false)
  const d = draft ?? saved
  const dirty = draft != null && FIELDS.some((k) => draft[k] !== saved[k])
  const set = (p: Partial<Draft>) => {
    setDraft({ ...d, ...p })
    setNote('')
  }

  useEffect(() => {
    if (draft && !FIELDS.some((k) => draft[k] !== saved[k])) setDraft(null)
  }, [draft, saved.host, saved.ssh_user, saved.vision_port, saved.calib_port, saved.vision_dir, saved.calib_dir, saved.models_dir]) // eslint-disable-line react-hooks/exhaustive-deps

  const save = async () => {
    if (!draft) return
    setErr('')
    const target = draft.host !== saved.host || draft.ssh_user !== saved.ssh_user || draft.vision_port !== saved.vision_port || draft.calib_port !== saved.calib_port
    const polling = ENDPOINTS.filter((e) => status?.[e.id].polling)
    if (target && polling.length) for (const e of polling) await disconnectLink(e.id)
    const patch = Object.fromEntries(FIELDS.filter((k) => draft[k] !== saved[k]).map((k) => [k, draft[k]]))
    const r = await patchConnection({ ...patch, host: draft.host.trim() })
    if (!r.ok) return void setErr(r.message)
    setDraft(null)
    setNote(target && polling.length ? 'Saved. The robot was disconnected because its address changed: connect again when ready.' : draft.host.trim() ? 'Saved. Nothing is contacted until you press Connect.' : 'Saved.')
  }

  return (
    <Card className={s.card} data-testid="robot-connection">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Connection</h3>
        {saved.host && <span className={s.mono}>{saved.ssh_user ? `${saved.ssh_user}@` : ''}{saved.host}</span>}
      </header>
      {setup && (
        <p className={s.setup} data-testid="robot-setup">
          No robot is set up. Enter the CM5 host (hostname, SSH alias or IPv4 address) and save. Nothing is contacted until you connect.
        </p>
      )}
      <form
        className={s.form}
        onSubmit={(e) => {
          e.preventDefault()
          void save()
        }}
      >
        <PropRow label="Host">
          <input className={s.text} aria-label="Host" data-testid="robot-host" placeholder="e.g. rcj-cm5.local" value={d.host} maxLength={253} autoFocus={setup} spellCheck={false} autoComplete="off" onChange={(e) => set({ host: e.target.value })} />
        </PropRow>
        <PropRow label="SSH user" hint="Empty: from ~/.ssh/config">
          <input className={s.text} aria-label="SSH user" data-testid="robot-user" value={d.ssh_user} maxLength={64} spellCheck={false} autoComplete="off" onChange={(e) => set({ ssh_user: e.target.value })} />
        </PropRow>
        <PropRow label="Vision port">
          <NumberField size="sm" aria-label="Vision port" value={d.vision_port} min={1} max={65535} step={1} onChange={(v) => set({ vision_port: v })} />
        </PropRow>
        <PropRow label="Calibration port">
          <NumberField size="sm" aria-label="Calibration port" value={d.calib_port} min={1} max={65535} step={1} onChange={(v) => set({ calib_port: v })} />
        </PropRow>
        <button type="button" className={s.more} aria-expanded={open} onClick={() => setOpen(!open)}>
          <ChevronDown size={12} className={cx(s.chev, !open && s.chevClosed)} />
          Remote directories
        </button>
        {open && (
          <>
            <PropRow label="Vision">
              <input className={s.text} aria-label="Vision directory" value={d.vision_dir} spellCheck={false} onChange={(e) => set({ vision_dir: e.target.value })} />
            </PropRow>
            <PropRow label="Calibration">
              <input className={s.text} aria-label="Calibration directory" value={d.calib_dir} spellCheck={false} onChange={(e) => set({ calib_dir: e.target.value })} />
            </PropRow>
            <PropRow label="Models">
              <input className={s.text} aria-label="Models directory" value={d.models_dir} spellCheck={false} onChange={(e) => set({ models_dir: e.target.value })} />
            </PropRow>
          </>
        )}
        {err && (
          <div className={s.err} role="alert" data-testid="robot-connection-error">
            {err}
          </div>
        )}
        {note && !dirty && (
          <div className={s.note} data-testid="robot-connection-note">
            {note}
          </div>
        )}
        <div className={s.row}>
          <Button type="submit" variant={setup ? 'primary' : 'default'} size="sm" disabled={!dirty} data-testid="robot-save">
            Save
          </Button>
          {dirty && (
            <Button size="sm" variant="ghost" onClick={() => (setDraft(null), setErr(''))}>
              Revert
            </Button>
          )}
        </div>
      </form>
    </Card>
  )
}

/** Per-endpoint state with explicit Connect / Disconnect. */
export function LinksCard() {
  const { status, serverNowMs } = useRobotStatus()
  const [err, setErr] = useState<Partial<Record<Endpoint, string>>>({})
  const [busy, setBusy] = useState<Endpoint | null>(null)
  const act = async (ep: Endpoint, call: (e: Endpoint) => Promise<Result<unknown>>) => {
    setBusy(ep)
    const r = await call(ep)
    setBusy(null)
    setErr((p) => ({ ...p, [ep]: r.ok ? '' : r.message }))
  }
  return (
    <Card className={s.card} data-testid="robot-links">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Status</h3>
      </header>
      <ul className={s.links}>
        {ENDPOINTS.map((e) => {
          const view = linkView(status, e.id, serverNowMs)
          const l = status?.[e.id]
          const on = !!l?.polling
          return (
            <li key={e.id} className={s.link} data-testid={`link-${e.id}`} data-state={view}>
              <div className={s.linkTop}>
                <span className={s.linkName}>{e.label}</span>
                <StateBadge view={view} testId={`link-${e.id}-state`} />
                {on ? (
                  <Button size="sm" icon={<Unplug />} loading={busy === e.id} onClick={() => void act(e.id, disconnectLink)} data-testid={`disconnect-${e.id}`}>
                    Disconnect
                  </Button>
                ) : (
                  <Button size="sm" icon={<Plug />} loading={busy === e.id} disabled={view === 'unconfigured'} onClick={() => void act(e.id, connectLink)} data-testid={`connect-${e.id}`}>
                    Connect
                  </Button>
                )}
              </div>
              <div className={s.linkDetail} data-testid={`link-${e.id}-detail`}>
                {linkDetail(view, l, serverNowMs)}
              </div>
              {(view === 'failed' || view === 'stale') && l?.last_error && (
                <div className={view === 'failed' ? s.errLine : s.dimLine} data-testid={`link-${e.id}-error`}>
                  {l.last_error}
                </div>
              )}
              {view === 'failed' && l && l.failures > 0 && <div className={s.dimLine}>{l.failures} failed attempt{l.failures === 1 ? '' : 's'}; it keeps retrying until you disconnect.</div>}
              {err[e.id] && (
                <div className={s.errLine} role="alert">
                  {err[e.id]}
                </div>
              )}
              <Telemetry ep={e.id} />
            </li>
          )
        })}
      </ul>
    </Card>
  )
}

function Telemetry({ ep }: { ep: Endpoint }) {
  const { status, serverNowMs } = useRobotStatus()
  const view = linkView(status, ep, serverNowMs)
  const l = status?.[ep]
  if (!l) return null
  if (!isLive(view)) {
    if (view === 'stale') return <div className={s.dimLine} data-testid={`tele-${ep}-stale`}>Telemetry hidden: last answer {formatAge(ageSeconds(l, serverNowMs))}.</div>
    return null
  }
  const t = l.telemetry
  if (!t) return <div className={s.dimLine}>Waiting for the first telemetry.</div>
  const items: [string, string][] =
    'proc_ms' in t
      ? [
          ['Victim', t.has_victim ? 'yes' : 'no'],
          ['CNN', t.cnn || '–'],
          ['Cognitive', t.cog || '–'],
          ['Process', `${t.proc_ms.toFixed(1)} ms`],
          ['FPS', t.fps.toFixed(1)],
        ]
      : [
          ['CPU temp', t.cpu_temp_c == null ? '–' : `${t.cpu_temp_c.toFixed(1)} °C`],
          ['CPU', `${t.cpu_percent.toFixed(0)} %`],
          ['Memory', `${t.mem_used_mb} / ${t.mem_total_mb} MB`],
          ['Stream', `${t.stream_fps.toFixed(1)} fps`],
        ]
  return (
    <dl className={s.tele} data-testid={`tele-${ep}`}>
      {items.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd className="tnum">{v}</dd>
        </div>
      ))}
    </dl>
  )
}
