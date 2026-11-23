import { useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Check, Copy, GitCompareArrows, Trash2, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { Link } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Button, Card, cx, EmptyState, Section, Spinner, toast } from '../../ds'
import { formatDuration } from '../../lib/format'
import { useHotkey } from '../../lib/hotkeys'
import { ApiError, patchRun, useRunDetail } from './api'
import { Artifacts } from './Artifacts'
import { DeleteRunDialog } from './DeleteDialog'
import { EvalDebug } from './EvalDebug'
import { compareHref, flatten, formatScalar, formatWhen, MAX_COMPARE, type RunDetail as Detail } from './model'
import { KindBadge, RunLink, StatusMark } from './parts'
import { RunMetrics } from './RunMetrics'
import { VisionInspector } from './VisionInspector'
import { useRunsUi } from './store'
import s from './Runs.module.css'

function Facts({ rows }: { rows: [string, React.ReactNode][] }) {
  return (
    <dl className={s.facts}>
      {rows.map(([k, v]) => (
        <div key={k} className={s.fact}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  )
}

function Values({ data, testId }: { data: Record<string, unknown>; testId?: string }) {
  const rows = flatten(data)
  if (!rows.length) return <p className={s.dim}>Empty</p>
  return (
    <dl className={s.facts} data-testid={testId}>
      {rows.map(([k, v]) => (
        <div key={k} className={s.fact}>
          <dt title={k}>{k}</dt>
          <dd className={s.mono}>{formatScalar(v)}</dd>
        </div>
      ))}
    </dl>
  )
}

/** Name, tags and notes. Server validation errors (422) are shown as they come. */
function EditForm({ run }: { run: Detail }) {
  const [name, setName] = useState(run.name)
  const [tags, setTags] = useState(run.tags)
  const [notes, setNotes] = useState(run.notes)
  const [draft, setDraft] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const qc = useQueryClient()
  const dirty = name !== run.name || notes !== run.notes || tags.join('\n') !== run.tags.join('\n')

  // follow the server while there are no local edits (another tab edited, or the run was updated)
  useEffect(() => {
    if (!dirty) {
      setName(run.name)
      setTags(run.tags)
      setNotes(run.notes)
    }
  }, [run.name, run.notes, run.tags]) // eslint-disable-line react-hooks/exhaustive-deps

  const addTags = (raw: string) => {
    const add = raw.split(',').map((t) => t.trim()).filter(Boolean)
    if (add.length) setTags((cur) => [...cur, ...add.filter((t) => !cur.includes(t))])
    setDraft('')
  }
  const onTagKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault()
      addTags(draft)
    } else if (e.key === 'Backspace' && !draft && tags.length) setTags(tags.slice(0, -1))
  }
  const save = async () => {
    setBusy(true)
    setError(null)
    const pending = draft.trim() ? [...tags, ...draft.split(',').map((t) => t.trim()).filter((t) => t && !tags.includes(t))] : tags
    const res = await patchRun(run.id, { ...(name !== run.name && { name }), ...(notes !== run.notes && { notes }), ...(pending.join('\n') !== run.tags.join('\n') && { tags: pending }) })
    setBusy(false)
    if (res.ok) {
      setDraft('')
      toast('Saved')
      await qc.invalidateQueries({ queryKey: ['runs'] })
    } else if (res.status === 404) setError('This run was deleted in the meantime.')
    else setError(res.message)
  }
  const revert = () => {
    setName(run.name)
    setTags(run.tags)
    setNotes(run.notes)
    setDraft('')
    setError(null)
  }
  return (
    <form
      className={s.form}
      onSubmit={(e) => {
        e.preventDefault()
        void save()
      }}
      data-testid="run-edit"
    >
      <label className={s.field}>
        <span className={s.label}>Name</span>
        <input className={s.input} aria-label="Run name" value={name} onChange={(e) => setName(e.target.value)} />
      </label>
      <div className={s.field}>
        <span className={s.label}>Tags</span>
        <div className={s.tagEdit}>
          {tags.map((t) => (
            <span key={t} className={s.chip}>
              {t}
              <button type="button" aria-label={`Remove tag ${t}`} onClick={() => setTags(tags.filter((x) => x !== t))}>
                <X size={10} />
              </button>
            </span>
          ))}
          <input className={s.tagInput} aria-label="Add tag" placeholder="Add tag, Enter" value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={onTagKey} onBlur={() => draft.trim() && addTags(draft)} />
        </div>
      </div>
      <label className={s.field}>
        <span className={s.label}>Notes</span>
        <textarea className={cx(s.input, s.textarea)} aria-label="Run notes" rows={4} value={notes} onChange={(e) => setNotes(e.target.value)} />
      </label>
      {error && (
        <p role="alert" className={s.err} data-testid="run-edit-error">
          {error}
        </p>
      )}
      <div className={s.formActions}>
        <Button size="sm" variant="primary" type="submit" loading={busy} disabled={!dirty && !draft.trim()} data-testid="run-save">
          Save
        </Button>
        <Button size="sm" variant="ghost" disabled={!dirty || busy} onClick={revert}>
          Revert
        </Button>
      </div>
    </form>
  )
}

function Lineage({ run }: { run: Detail }) {
  return (
    <div data-testid="lineage" className={s.lineage}>
      <div>
        <div className={s.label}>Parents</div>
        {run.parent_runs.length ? run.parent_runs.map((p) => <RunLink key={p.id} id={p.id} kind={p.kind} name={p.name} status={p.status} missing={p.missing} />) : <span className={s.dim}>none</span>}
      </div>
      <div>
        <div className={s.label}>Children</div>
        {run.children.length ? run.children.map((c) => <RunLink key={c.id} id={c.id} kind={c.kind} name={c.name} status={c.status} />) : <span className={s.dim}>none</span>}
      </div>
    </div>
  )
}

function Gone({ id }: { id: string }) {
  const back = useRunsUi((x) => x.listSearch)
  return (
    <EmptyState
      title="This run no longer exists"
      description={<span className={s.mono}>{id}</span>}
      action={
        <Button size="sm" onClick={() => navigate(`/runs${back}`)} data-testid="run-gone">
          Back to runs
        </Button>
      }
    />
  )
}

export function RunDetail({ id }: { id: string }) {
  const q = useRunDetail(id)
  const run = q.data
  const back = useRunsUi((x) => x.listSearch)
  const selected = useRunsUi((x) => x.selected)
  const [del, setDel] = useState(false)
  const [copied, setCopied] = useState(false)
  const deleteTick = useRunsUi((x) => x.deleteTick)
  const seenTick = useRef(deleteTick)
  useEffect(() => {
    if (deleteTick !== seenTick.current) {
      seenTick.current = deleteTick
      setDel(true)
    }
  }, [deleteTick])
  const events = useMemo(() => run?.metrics_info.events ?? {}, [run?.metrics_info.events])

  const compareWith = () => {
    const ids = selected.includes(id) ? selected : [...selected.slice(0, MAX_COMPARE - 1), id]
    if (ids.length < 2) {
      useRunsUi.getState().setSelected(ids)
      toast('Tick another run in the list, then compare', { action: { label: 'Open list', onClick: () => navigate(`/runs${back}`) } })
      return
    }
    useRunsUi.getState().setSelected(ids)
    navigate(compareHref({ ids }))
  }
  useHotkey({ id: 'runs.detail.up', combo: 'u', scope: 'section:runs', description: 'Back to the runs list', when: () => /^\/runs\/(?!compare$)[^/]+$/.test(location.pathname), run: () => navigate(`/runs${back}`) })
  useHotkey({ id: 'runs.detail.compare', combo: 'c', scope: 'section:runs', description: 'Compare this run with the ticked runs', when: () => /^\/runs\/(?!compare$)[^/]+$/.test(location.pathname), run: compareWith })
  useHotkey({ id: 'runs.detail.delete', combo: 'Delete', scope: 'section:runs', description: 'Delete this run', when: () => /^\/runs\/(?!compare$)[^/]+$/.test(location.pathname) && !!run, run: () => setDel(true) })

  if (q.isPending) return <div className={s.center}><Spinner size={18} label="Loading run" /></div>
  if (q.isError) {
    if (q.error instanceof ApiError && q.error.status === 404) return <Gone id={id} />
    return <EmptyState title="Could not load the run" description={(q.error as Error).message} action={<Button size="sm" onClick={() => void q.refetch()}>Retry</Button>} />
  }
  if (!run) return null
  const running = run.status === 'running'
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(run.id)
      setCopied(true)
      setTimeout(() => setCopied(false), 1200)
    } catch {
      toast('Could not copy')
    }
  }
  return (
    <div className={s.detail} data-testid="run-detail" data-status={run.status}>
      <header className={s.detailHead}>
        <Link href={`/runs${back}`} className={s.backLink} data-testid="runs-back">
          <ArrowLeft size={13} /> Runs
        </Link>
        <h2 className={s.h2} title={run.name}>{run.name || run.id}</h2>
        <StatusMark status={run.status} />
        <KindBadge kind={run.kind} />
        <span className={s.grow} />
        <Button size="sm" icon={<GitCompareArrows />} onClick={compareWith} data-testid="run-compare">
          Compare
        </Button>
        <Button size="sm" variant="danger" icon={<Trash2 />} disabled={running} title={running ? 'A running run cannot be deleted' : 'Delete this run'} onClick={() => setDel(true)} data-testid="run-delete">
          Delete
        </Button>
      </header>
      <div className={s.cols}>
        <div className={s.main}>
          <Section title="Metrics" card>
            <RunMetrics runId={run.id} running={running} events={events} />
          </Section>
          {run.kind === 'eval' && !running && (
            <Section title="Detector debug" collapsible defaultOpen card>
              <EvalDebug runId={run.id} />
            </Section>
          )}
          <Section title="Vision Replay & Hard Examples" collapsible defaultOpen card>
            <VisionInspector runId={run.id} />
          </Section>
          <Section title={`Artifacts (${run.artifacts.length}${run.artifacts_truncated ? '+' : ''})`} card>
            <Artifacts runId={run.id} items={run.artifacts} truncated={run.artifacts_truncated} />
          </Section>
        </div>
        <aside className={s.side}>
          <Card className={s.sideCard}>
            <Facts
              rows={[
                ['ID', <span key="id" className={s.idRow}><span className={s.mono} data-testid="run-id">{run.id}</span><button type="button" className={s.copy} onClick={() => void copy()} aria-label="Copy run id">{copied ? <Check size={12} /> : <Copy size={12} />}</button></span>],
                ['Started', formatWhen(run.created)],
                ['Ended', run.ended != null ? formatWhen(run.ended) : running ? 'running' : '–'],
                ['Took', run.ended != null ? formatDuration(run.ended - run.created) : '–'],
                ['Git', <span key="git" className={s.mono}>{run.git.sha}{run.git.dirty ? ' (dirty)' : ''}</span>],
              ]}
            />
          </Card>
          <Section title="Edit" collapsible defaultOpen card>
            <EditForm run={run} />
          </Section>
          <Section title="Summary" collapsible defaultOpen card>
            <Values data={run.summary} testId="run-summary" />
          </Section>
          <Section title="Lineage" collapsible defaultOpen card>
            <Lineage run={run} />
          </Section>
          <Section title="Config" collapsible defaultOpen={false} card>
            <Values data={run.config} testId="run-config" />
          </Section>
          <Section title="Inputs" collapsible defaultOpen={false} card>
            <Values data={run.inputs} testId="run-inputs" />
          </Section>
        </aside>
      </div>
      <DeleteRunDialog
        run={run}
        open={del}
        onOpenChange={setDel}
        onDone={(how) => {
          toast(how === 'gone' ? 'This run was already deleted' : 'Run deleted')
          navigate(`/runs${back}`)
        }}
      />
    </div>
  )
}
