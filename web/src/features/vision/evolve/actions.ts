import { create } from 'zustand'
import { toast } from '../../../ds'
import { navigate } from 'wouter/use-browser-location'
import type { Result } from '../editor'
import { fetchTab, refreshTabs, useEditor } from '../api'
import type { TabDetail } from '../model'
import { downloadCpp, saveCandidate, toVisionNew, toVisionReplace, type PresetSaved } from './api'
import { toVisionProblem } from './model'
import { useEvolve } from './store'

/** (The project compiles without `strict`, so outcomes are plain shapes, not unions.) */
export interface Problem {
  kind: 'limit' | 'stale' | 'gone' | 'other'
  text: string
}
export interface ReplaceOutcome {
  ok: boolean
  detail: TabDetail | null
  adopted: boolean
  problem: Problem | null
}

/** Everything `replaceTab` needs from the outside, so the sequence can be tested without a server or an editor. */
export interface ReplaceIO {
  editorTabId(): string | null
  editorRev(): number
  /** True when the editor holds no unsent edit (its status is idle or saved). */
  editorSettled(): boolean
  flush(): Promise<void>
  fetchRev(tab: string): Promise<Result<number>>
  replace(target: string, baseRev: number): Promise<Result<TabDetail>>
  adopt(d: TabDetail): void
  refreshTabs(): void
}

/**
 * Replace a tab with the candidate. The graph goes through a guarded PUT (`base_rev`), so first make sure the revision is
 * the current one: for the tab open in the editor that means committing its pending edits and taking the editor's
 * revision, for any other tab asking the server. Afterwards the editor adopts the new graph, but only if the user did not
 * edit meanwhile (that edit would otherwise be thrown away; the editor reconciles it through its own 409 path).
 */
export async function replaceTab(io: ReplaceIO, target: string): Promise<ReplaceOutcome> {
  const inEditor = io.editorTabId() === target
  let rev: number
  if (inEditor) {
    await io.flush()
    rev = io.editorRev()
  } else {
    const r = await io.fetchRev(target)
    if (!r.ok) return { ok: false, detail: null, adopted: false, problem: toVisionProblem('replace', r.status, r.errors) }
    rev = r.data
  }
  const res = await io.replace(target, rev)
  if (!res.ok) return { ok: false, detail: null, adopted: false, problem: toVisionProblem('replace', res.status, res.errors) }
  let adopted = false
  if (io.editorTabId() === target && io.editorSettled()) {
    io.adopt(res.data)
    adopted = true
  }
  io.refreshTabs()
  return { ok: true, detail: res.data, adopted, problem: null }
}

export function liveReplaceIO(job: string, candidate: number | null): ReplaceIO {
  const ed = () => useEditor.getState()
  return {
    editorTabId: () => ed().tabId,
    editorRev: () => ed().rev,
    editorSettled: () => ed().status === 'idle' || ed().status === 'saved',
    flush: () => ed().flush(),
    fetchRev: async (tab) => {
      const r = await fetchTab(tab)
      return { ...r, data: r.ok ? r.data.rev : 0 }
    },
    replace: (target, baseRev) => toVisionReplace(job, candidate, target, baseRev),
    adopt: (d) => ed().open(d),
    refreshTabs: () => void refreshTabs(),
  }
}

/** Candidate -> a NEW Vision tab. Reports the limit (409) and eviction (404) as problems instead of throwing. */
export async function openAsNewTab(job: string, candidate: number | null, name?: string): Promise<{ ok: boolean; detail: TabDetail | null; problem: Problem | null }> {
  const r = await toVisionNew(job, candidate, name)
  void refreshTabs()
  if (!r.ok) return { ok: false, detail: null, problem: toVisionProblem('new_tab', r.status, r.errors) }
  return { ok: true, detail: r.data, problem: null }
}

export function notifyNewTab(tab: TabDetail): void {
  toast(`Created tab "${tab.name}"`, { action: { label: 'Open', onClick: () => navigate(`/vision/${tab.id}`) } })
}

export interface SaveOutcome {
  ok: boolean
  saved: PresetSaved | null
  /** 409: a file of that name exists and `overwrite` was not set. */
  exists: boolean
  text: string
}

/** Save the candidate pipeline. An existing file is reported (`exists`), never overwritten unless asked. */
export async function savePipeline(job: string, candidate: number | null, name: string, overwrite: boolean): Promise<SaveOutcome> {
  const r = await saveCandidate(job, candidate, name, overwrite)
  if (r.ok) return { ok: true, saved: r.data, exists: false, text: '' }
  if (r.status === 409 && !overwrite) return { ok: false, saved: null, exists: true, text: '' }
  if (r.status === 404) return { ok: false, saved: null, exists: false, text: 'That candidate is no longer available.' }
  return { ok: false, saved: null, exists: false, text: r.errors[0] ?? `save failed (${r.status})` }
}

export async function cppDownload(job: string, candidate: number | null): Promise<void> {
  const err = await downloadCpp(job, candidate)
  if (err) toast.error(err)
}

export const useEvolveDialogs = create<{ replace: boolean; save: boolean; setReplace(o: boolean): void; setSave(o: boolean): void }>((set) => ({
  replace: false,
  save: false,
  setReplace: (replace) => set({ replace }),
  setSave: (save) => set({ save }),
}))

export const sel = () => {
  const { jobId, selected, detail } = useEvolve.getState()
  return { jobId, selected, hasCandidate: detail != null && (detail.champion != null || selected != null) }
}

/** Candidate -> new tab (the default action). A full tab list offers to replace one instead. */
export async function actionNewTab(): Promise<void> {
  const { jobId, selected, hasCandidate } = sel()
  if (!jobId || !hasCandidate) return
  const r = await openAsNewTab(jobId, selected)
  if (r.ok && r.detail) return notifyNewTab(r.detail)
  const p = r.problem!
  if (p.kind === 'limit') toast.error(p.text, { action: { label: 'Replace a tab…', onClick: () => useEvolveDialogs.getState().setReplace(true) } })
  else toast.error(p.text)
}

export async function actionCpp(): Promise<void> {
  const { jobId, selected, hasCandidate } = sel()
  if (jobId && hasCandidate) await cppDownload(jobId, selected)
}

export function openReplace(): void {
  if (sel().hasCandidate) useEvolveDialogs.getState().setReplace(true)
}
export function openSave(): void {
  if (sel().hasCandidate) useEvolveDialogs.getState().setSave(true)
}

