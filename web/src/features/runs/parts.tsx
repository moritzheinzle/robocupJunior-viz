import { Ban, CheckCircle2, CircleAlert, LoaderCircle } from 'lucide-react'
import { Link } from 'wouter'
import { Badge, cx } from '../../ds'
import type { RunStatus } from './model'
import s from './Runs.module.css'

const STATUS_ICON: Record<RunStatus, typeof Ban> = { running: LoaderCircle, succeeded: CheckCircle2, failed: CircleAlert, cancelled: Ban }

/** Status as icon + word: shape carries the meaning, failed alone uses the danger token. */
export function StatusMark({ status, bare }: { status: RunStatus; bare?: boolean }) {
  const Icon = STATUS_ICON[status]
  return (
    <span className={cx(s.status, s[`st_${status}`])} data-status={status}>
      <Icon size={13} className={status === 'running' ? s.spin : undefined} aria-hidden />
      {!bare && status}
    </span>
  )
}

export function KindBadge({ kind }: { kind: string | null | undefined }) {
  return <Badge variant="outline">{kind ?? 'unknown'}</Badge>
}

/** A run as a link with its kind and name, or the id struck through when the run no longer exists. */
export function RunLink({ id, kind, name, status, missing }: { id: string; kind?: string | null; name?: string; status?: RunStatus | null; missing?: boolean }) {
  if (missing)
    return (
      <span className={s.refRow} data-testid="run-ref-missing">
        <Badge variant="outline">missing</Badge>
        <span className={s.missingId} title="This run was deleted or never existed">
          {id}
        </span>
      </span>
    )
  return (
    <span className={s.refRow}>
      {status && <StatusMark status={status} bare />}
      <KindBadge kind={kind} />
      <Link href={`/runs/${encodeURIComponent(id)}`} className={s.link} title={id}>
        {name || id}
      </Link>
    </span>
  )
}
