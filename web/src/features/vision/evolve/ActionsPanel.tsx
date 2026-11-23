import { Code2, FilePlus2, Replace, Save } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Button, ConfirmDialog, Dialog, toast } from '../../../ds'
import { queryClient } from '../../../api/queryClient'
import { useEditor, useTabs, presetsQuery } from '../api'
import { cleanPresetName } from '../presets'
import { liveReplaceIO, openReplace, openSave, actionCpp, actionNewTab, replaceTab, savePipeline, sel, useEvolveDialogs, type Problem } from './actions'
import { formatMs, resolveSelection } from './model'
import { useEvolve } from './store'
import s from './Evolve.module.css'

function ReplaceDialog() {
  const open = useEvolveDialogs((d) => d.replace)
  const { data: list } = useTabs()
  const [target, setTarget] = useState('')
  const [confirm, setConfirm] = useState(false)
  const [problem, setProblem] = useState<Problem | null>(null)
  const [busy, setBusy] = useState(false)
  const tabs = list?.tabs ?? []
  const name = tabs.find((t) => t.id === target)?.name ?? target
  useEffect(() => {
    if (!open) return
    setProblem(null)
    setConfirm(false)
    setTarget((t) => (tabs.some((x) => x.id === t) ? t : (useEditor.getState().tabId ?? list?.active ?? tabs[0]?.id ?? '')))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])
  const close = () => useEvolveDialogs.getState().setReplace(false)
  const doReplace = async () => {
    const { jobId, selected } = sel()
    if (!jobId || !target) return
    setBusy(true)
    const r = await replaceTab(liveReplaceIO(jobId, selected), target)
    setBusy(false)
    if (r.ok && r.detail) {
      close()
      toast(`Replaced "${r.detail.name}" with the candidate`)
    } else setProblem(r.problem)
  }
  return (
    <>
      <Dialog
        open={open && !confirm}
        onOpenChange={(o) => !o && close()}
        title="Replace a Vision tab"
        description="The candidate's graph overwrites the tab's graph. Its source stays. Pick Open as new tab instead to keep everything."
        footer={
          <>
            <Button onClick={close}>Cancel</Button>
            <Button variant="danger" disabled={!target} onClick={() => setConfirm(true)} data-testid="evolve-replace-go">
              Replace…
            </Button>
          </>
        }
      >
        <ul className={s.tabPick} aria-label="Tab to replace" data-testid="evolve-replace-tabs">
          {tabs.map((t) => (
            <li key={t.id}>
              <button type="button" className={s.tabPickItem} aria-pressed={t.id === target} data-selected={t.id === target || undefined} onClick={() => { setTarget(t.id); setProblem(null) }}>
                {t.name}
              </button>
            </li>
          ))}
        </ul>
        {problem && (
          <p className={s.errText} role="alert" data-testid="evolve-replace-problem" data-kind={problem.kind}>
            {problem.text}
            {problem.kind === 'stale' && ' Review the tab, then replace again if you still want to.'}
          </p>
        )}
      </Dialog>
      <ConfirmDialog
        open={open && confirm}
        onOpenChange={(o) => !o && setConfirm(false)}
        title={`Replace "${name}"?`}
        description={busy ? 'Replacing…' : 'Its current graph is lost. Pending edits in the editor are saved first, so nothing the tab held is overwritten without being committed.'}
        confirmLabel="Replace tab"
        destructive
        onConfirm={() => {
          setConfirm(false)
          void doReplace()
        }}
      />
    </>
  )
}

function SaveDialog() {
  const open = useEvolveDialogs((d) => d.save)
  const [name, setName] = useState('')
  const [overwrite, setOverwrite] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (open) {
      setError(null)
      setOverwrite(null)
    }
  }, [open])
  const close = () => useEvolveDialogs.getState().setSave(false)
  const save = async (clean: string, force: boolean) => {
    const { jobId, selected } = sel()
    if (!jobId) return
    const r = await savePipeline(jobId, selected, clean, force)
    if (r.ok && r.saved) {
      void queryClient.invalidateQueries({ queryKey: presetsQuery.queryKey })
      toast(`Saved ${r.saved.path}`)
      setName('')
      close()
    } else if (r.exists) setOverwrite(clean)
    else setError(r.text)
  }
  const clean = cleanPresetName(name)
  return (
    <>
      <Dialog
        open={open && overwrite == null}
        onOpenChange={(o) => !o && close()}
        title="Save pipeline"
        description="Writes the candidate to assets/vision_pipelines, where the Presets dialog and the ImGui app find it."
        footer={
          <>
            <Button onClick={close}>Cancel</Button>
            <Button variant="primary" disabled={!clean} onClick={() => void save(clean, false)} data-testid="evolve-save-go">
              Save
            </Button>
          </>
        }
      >
        <input
          className={s.textInput}
          aria-label="Pipeline name"
          placeholder="Name, e.g. evolved_smiley"
          autoFocus
          value={name}
          maxLength={80}
          onChange={(e) => {
            setName(e.target.value)
            setError(null)
          }}
          onKeyDown={(e) => e.key === 'Enter' && clean && void save(clean, false)}
        />
        {error && (
          <p className={s.errText} role="alert">
            {error}
          </p>
        )}
      </Dialog>
      <ConfirmDialog
        open={open && overwrite != null}
        onOpenChange={(o) => !o && setOverwrite(null)}
        title="Overwrite existing pipeline?"
        description={`A pipeline named "${overwrite}" already exists in assets/vision_pipelines. Saving replaces its contents.`}
        confirmLabel="Overwrite"
        destructive
        onConfirm={() => {
          const n = overwrite
          setOverwrite(null)
          if (n) void save(n, true)
        }}
      />
    </>
  )
}

/** The chosen candidate's numbers and what can be done with it. */
export function ActionsPanel() {
  const jobId = useEvolve((e) => e.jobId)
  const champion = useEvolve((e) => e.detail?.champion ?? null)
  const pareto = useEvolve((e) => e.detail?.pareto)
  const population = useEvolve((e) => e.detail?.population)
  const picked = useEvolve((e) => e.selected)
  const selection = useMemo(() => resolveSelection(pareto && population ? { champion, pareto, population } : null, picked), [champion, pareto, population, picked])
  const c = selection.candidate
  const label = selection.id == null ? 'Champion' : 'Candidate'
  const enabled = jobId != null && (c != null || selection.id != null)
  return (
    <div className={s.actions} data-testid="evolve-actions">
      <div className={s.figTitle}>
        <span>{c ? `${label} #${c.id}` : selection.id != null ? `Candidate #${selection.id}` : 'Champion'}</span>
      </div>
      {c ? (
        <dl className={s.facts}>
          <dt>Quality</dt>
          <dd className="tnum">{c.quality.toFixed(3)}</dd>
          <dt>Val F1</dt>
          <dd className="tnum">{c.metrics.val_f1.toFixed(3)}</dd>
          <dt>Train F1</dt>
          <dd className="tnum">{c.metrics.train_f1.toFixed(3)}</dd>
          <dt>Mean IoU</dt>
          <dd className="tnum">{c.metrics.mean_iou.toFixed(2)}</dd>
          <dt>Precision</dt>
          <dd className="tnum">{c.metrics.precision.toFixed(2)}</dd>
          <dt>Recall</dt>
          <dd className="tnum">{c.metrics.recall.toFixed(2)}</dd>
          <dt>FP per frame</dt>
          <dd className="tnum">{c.metrics.avg_fp_per_frame.toFixed(2)}</dd>
          <dt>Latency</dt>
          <dd className="tnum">{formatMs(c.metrics.avg_ms)} ms</dd>
          <dt>Nodes</dt>
          <dd className="tnum">{c.metrics.active_nodes}</dd>
        </dl>
      ) : (
        <p className={s.note}>{selection.stale ? 'This candidate is no longer in the lists. Actions still work while the server keeps it.' : 'No candidate yet.'}</p>
      )}
      {c?.metrics.error && <p className={s.errText}>{c.metrics.error}</p>}
      <div className={s.actionRow}>
        <Button variant="primary" size="sm" icon={<FilePlus2 />} disabled={!enabled} onClick={() => void actionNewTab()} data-testid="evolve-to-new-tab">
          Open as new tab
        </Button>
        <Button size="sm" icon={<Replace />} disabled={!enabled} onClick={openReplace} data-testid="evolve-to-replace">
          Replace tab…
        </Button>
        <Button size="sm" icon={<Code2 />} disabled={!enabled} onClick={() => void actionCpp()} data-testid="evolve-cpp">
          C++
        </Button>
        <Button size="sm" icon={<Save />} disabled={!enabled} onClick={openSave} data-testid="evolve-save">
          Save…
        </Button>
      </div>
      <ReplaceDialog />
      <SaveDialog />
    </div>
  )
}
