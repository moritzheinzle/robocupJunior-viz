import { useEffect, useState } from 'react'
import { Link } from 'wouter'
import { Button, Dialog } from '../../ds'
import { useScope } from '../../lib/hotkeys'
import s from './Runs.module.css'
import { deleteRun } from './api'
import { classifyDelete } from './model'

export type DeleteResult = 'deleted' | 'gone'

export interface DeleteDialogProps {
  run: { id: string; name: string; status: string }
  open: boolean
  onOpenChange: (o: boolean) => void
  /** The run is gone (deleted here, or already deleted elsewhere). */
  onDone: (how: DeleteResult) => void
}

/**
 * Two-step delete. Step 1 confirms. If the server answers 409 with dependents, step 2 lists them and needs its own
 * explicit confirm before the request is repeated with force. A running run cannot be deleted at all.
 */
export function DeleteRunDialog({ run, open, onOpenChange, onDone }: DeleteDialogProps) {
  useScope('dialog', open)
  const [dependents, setDependents] = useState<string[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (open) {
      setDependents(null)
      setError(null)
    }
  }, [open])
  const running = run.status === 'running'

  const attempt = async (force: boolean) => {
    setBusy(true)
    setError(null)
    try {
      const res = await deleteRun(run.id, force)
      const out = classifyDelete(res.status, res.body, force)
      if (out.kind === 'deleted' || out.kind === 'gone') {
        onOpenChange(false)
        onDone(out.kind)
      } else if (out.kind === 'dependents') setDependents(out.ids)
      else if (out.kind === 'running') setError('This run is still running. Cancel its job first, then delete it.')
      else setError(out.message)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Delete failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={dependents ? 'Other runs depend on this run' : 'Delete run?'}
      width={460}
      description={
        dependents ? (
          <>
            {dependents.length} run{dependents.length === 1 ? '' : 's'} list this run as a parent. Deleting it leaves them with a missing parent.
          </>
        ) : (
          <>
            <strong>{run.name || run.id}</strong> and all its metrics and artifacts are removed from disk. This cannot be undone.
          </>
        )
      }
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>Cancel</Button>
          {dependents ? (
            <Button variant="danger" loading={busy} onClick={() => void attempt(true)} data-testid="run-delete-force">
              Delete anyway
            </Button>
          ) : (
            <Button variant="danger" loading={busy} disabled={running} onClick={() => void attempt(false)} data-testid="run-delete-confirm">
              Delete
            </Button>
          )}
        </>
      }
    >
      {running && !dependents && <p role="alert">A running run cannot be deleted.</p>}
      {dependents && (
        <ul data-testid="run-dependents" style={{ margin: 0, padding: 0, listStyle: 'none', maxHeight: 180, overflow: 'auto', fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
          {dependents.map((d) => (
            <li key={d}>
              <Link href={`/runs/${encodeURIComponent(d)}`} className={s.link} onClick={() => onOpenChange(false)}>
                {d}
              </Link>
            </li>
          ))}
        </ul>
      )}
      {error && (
        <p role="alert" data-testid="run-delete-error" style={{ color: 'var(--danger)', margin: 'var(--space-2) 0 0' }}>
          {error}
        </p>
      )}
    </Dialog>
  )
}
