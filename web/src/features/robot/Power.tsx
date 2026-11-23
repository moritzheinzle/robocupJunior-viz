import { Power, RotateCw, RefreshCw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Button, Card, Dialog, toast } from '../../ds'
import { confirmPower, requestPowerToken, useRobotStatus } from './api'
import { POWER, type PowerAction } from './model'
import { useRobot } from './store'
import s from './Robot.module.css'

type Phase = 'asking' | 'ready' | 'expired' | 'sending' | 'error'

/**
 * Two-step power action. Opening the dialog asks the server for a single-use token (nothing is sent to the robot yet).
 * Confirm sends that token back. The token lives only in this component's ref: never rendered, logged, stored or put in a URL.
 * A 403 (expired, used or for another action) asks the user again; the action is never retried automatically.
 */
export function PowerDialog({ action, onClose }: { action: PowerAction; onClose: () => void }) {
  const { status } = useRobotStatus()
  const token = useRef<string | null>(null)
  const deadline = useRef(0)
  const [phase, setPhase] = useState<Phase>('asking')
  const [host, setHost] = useState(status?.host ?? '')
  const [msg, setMsg] = useState('')
  const [left, setLeft] = useState(0)
  const [round, setRound] = useState(0)
  const info = POWER[action]

  useEffect(() => {
    let live = true
    token.current = null
    setPhase('asking')
    setMsg('')
    void requestPowerToken(action).then((r) => {
      if (!live) return
      if (!r.ok) {
        setPhase('error')
        setMsg(r.message)
        return
      }
      token.current = r.data.token ?? null
      setHost(r.data.host)
      deadline.current = Date.now() + (r.data.expires_in_s ?? 30) * 1000
      setLeft(Math.ceil((r.data.expires_in_s ?? 30)))
      setPhase(token.current ? 'ready' : 'error')
      if (!token.current) setMsg('The server did not issue a confirmation.')
    })
    return () => {
      live = false
      token.current = null
    }
  }, [action, round])

  useEffect(() => {
    if (phase !== 'ready') return
    const t = setInterval(() => {
      const rest = Math.ceil((deadline.current - Date.now()) / 1000)
      setLeft(Math.max(0, rest))
      if (rest <= 0) {
        token.current = null
        setPhase('expired')
        setMsg('The confirmation expired. Nothing was sent to the robot.')
      }
    }, 250)
    return () => clearInterval(t)
  }, [phase])

  const confirm = async () => {
    const tk = token.current
    if (!tk || Date.now() >= deadline.current) {
      token.current = null
      setPhase('expired')
      setMsg('The confirmation expired. Nothing was sent to the robot.')
      return
    }
    token.current = null // single use: gone before the request leaves
    setPhase('sending')
    const r = await confirmPower(action, tk)
    if (r.ok) {
      toast.success(r.data.message || `${info.label} sent to ${r.data.host}`)
      onClose()
      return
    }
    setPhase(r.status === 403 ? 'expired' : 'error')
    setMsg(r.status === 403 ? 'The confirmation was rejected: it expired, was already used, or belongs to another action or host. Ask again to continue.' : r.message)
  }

  const name = host || status?.host || 'the robot'
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={info.title}
      description={
        <>
          {info.label} <strong data-testid="power-host">{name}</strong>. {info.effect}
        </>
      }
      footer={
        <>
          <Button onClick={onClose} data-testid="power-cancel">
            Cancel
          </Button>
          {phase === 'expired' || phase === 'error' ? (
            <Button variant="primary" onClick={() => setRound((n) => n + 1)} data-testid="power-again">
              Ask again
            </Button>
          ) : (
            <Button variant={info.destructive ? 'danger' : 'primary'} loading={phase === 'sending'} disabled={phase !== 'ready'} onClick={() => void confirm()} data-testid="power-confirm">
              {info.label} {name}
            </Button>
          )}
        </>
      }
    >
      <div className={s.powerBody} data-testid="power-dialog" data-phase={phase} data-action={action}>
        {phase === 'asking' && <span className={s.dim}>Requesting a confirmation…</span>}
        {phase === 'ready' && (
          <span className={s.dim} data-testid="power-left">
            Confirmation valid for {left} s. Nothing has been sent yet.
          </span>
        )}
        {phase === 'sending' && <span className={s.dim}>Sending…</span>}
        {msg && (phase === 'expired' || phase === 'error') && (
          <div className={s.err} role="alert" data-testid="power-error">
            {msg}
          </div>
        )}
      </div>
    </Dialog>
  )
}

/** Power controls. Every button only opens the confirm dialog (owned by the screen, so palette commands share it). */
export function PowerCard() {
  const { status } = useRobotStatus()
  const ask = useRobot((r) => r.askPower)
  const off = !status?.configured
  return (
    <Card className={s.card} data-testid="robot-power">
      <header className={s.cardHead}>
        <h3 className={s.cardTitle}>Power</h3>
      </header>
      <div className={s.row}>
        <Button size="sm" icon={<RotateCw />} disabled={off} onClick={() => ask('reboot')} data-testid="power-reboot">
          Reboot
        </Button>
        <Button size="sm" icon={<Power />} disabled={off} onClick={() => ask('shutdown')} data-testid="power-shutdown">
          Shut down
        </Button>
        <Button size="sm" icon={<RefreshCw />} disabled={off} onClick={() => ask('restart_stream')} data-testid="power-restart">
          Restart stream
        </Button>
      </div>
      <p className={s.hint}>Each action asks for confirmation first and names the host.</p>
    </Card>
  )
}
