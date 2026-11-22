/** Async editor actions (server round trips). Kept out of components so commands, menus and tests share them. */
import { toast } from '../../ds'
import { queryClient } from '../../api/queryClient'
import { socket } from '../../ws/socket'
import { applyDoc, fetchLiveMaze, loadMazeFile, saveDoc, slug, validateDoc } from './api'
import { blankDoc } from './edit'
import { selectUnsaved, useMaze } from './store'
import type { MazeDoc } from './types'
import { useMazeUi } from './ui'

let loading = false

/** Run `run` now, or after the user confirms discarding unsaved edits. */
export function guardDiscard(what: string, run: () => void): void {
  if (!selectUnsaved(useMaze.getState())) {
    run()
    return
  }
  useMazeUi.getState().setConfirm({
    title: 'Discard unsaved edits?',
    description: `${what} replaces the maze in the editor. Edits that are not saved will be lost.`,
    confirmLabel: 'Discard and continue',
    run,
  })
}

/** Load the arena's live maze into the editor when it is empty, or when it is clean and the arena maze moved on. */
export async function syncFromServer(): Promise<void> {
  if (loading) return
  const st = useMaze.getState()
  if (st.hist && selectUnsaved(st)) return
  try {
    const live = await fetchLiveMaze()
    const cur = useMaze.getState()
    if (!cur.hist || (!selectUnsaved(cur) && cur.rev !== live.rev)) cur.load(live.doc, { path: live.path, rev: live.rev })
  } catch (e) {
    toast.error(`Could not load the maze: ${(e as Error).message}`)
  }
}

export async function openMazeFile(path: string): Promise<void> {
  loading = true
  try {
    await loadMazeFile(path)
    const live = await fetchLiveMaze()
    useMaze.getState().load(live.doc, { path: live.path ?? path, rev: live.rev })
    void queryClient.invalidateQueries({ queryKey: ['mazes'] })
  } catch (e) {
    toast.error(`Could not open ${path}: ${(e as Error).message}`)
  } finally {
    loading = false
  }
}

export function newBlankMaze(cols = 8, rows = 8): void {
  guardDiscard('A new maze', () => useMaze.getState().load(blankDoc(cols, rows), { applied: false, saved: false }))
}

/** Rebuild the 3D scene from the edited document (a job; `maze.changed` marks the editor clean). */
export async function applyToArena(): Promise<void> {
  const st = useMaze.getState()
  const doc = st.hist?.present
  if (!doc) return
  st.markApplying(doc)
  try {
    const res = await applyDoc(doc)
    useMaze.getState().markApplied(doc)
    if (res.rev != null) useMaze.setState({ rev: res.rev })
    const errs = res.issues.filter((i) => i.severity === 'error').length
    toast.success(errs ? `Applied to 3D with ${errs} rule error${errs > 1 ? 's' : ''}` : 'Applied to 3D')
  } catch (e) {
    useMaze.setState({ pendingApply: null })
    toast.error(`Apply failed: ${(e as Error).message}`)
  }
}

export async function saveMaze(path: string, format: '2027' | 'v1' = '2027'): Promise<boolean> {
  const doc = useMaze.getState().hist?.present
  if (!doc) return false
  try {
    const res = await saveDoc(doc, path, format)
    useMaze.getState().markSaved(doc, res.path)
    void queryClient.invalidateQueries({ queryKey: ['mazes'] })
    toast.success(`Saved ${res.path}`)
    return true
  } catch (e) {
    toast.error(`Save failed: ${(e as Error).message}`)
    return false
  }
}

/** Default file name of the current maze inside the user maze folder. */
export const defaultSavePath = (doc: MazeDoc): string => `${slug(doc.name)}.rcjmaze.json`

export async function validateNow(): Promise<void> {
  const st = useMaze.getState()
  const doc = st.hist?.present
  if (!doc) return
  st.setValidating(true)
  try {
    useMaze.getState().setIssues(doc, await validateDoc(doc))
  } catch (e) {
    useMaze.setState({ validating: false })
    toast.error(`Validation failed: ${(e as Error).message}`)
  }
}

/** React to the server's `maze.changed` event: our own apply marks the editor clean, a foreign change reloads a clean editor. */
export function bindMazeEvents(): () => void {
  return socket.subscribeTopic('events', (data) => {
    const ev = data as { kind?: string; maze_rev?: number } | null
    if (ev?.kind !== 'maze.changed') return
    const st = useMaze.getState()
    if (st.pendingApply) {
      st.markApplied()
      if (typeof ev.maze_rev === 'number') useMaze.setState({ rev: ev.maze_rev })
    } else void syncFromServer()
  })
}
