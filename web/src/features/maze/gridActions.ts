/** Grid resize request (with loss confirmation) and the opt-in auto-apply loop of the Maze editor. */
import { applyToArena } from './actions'
import { canResize, describeLoss, lossIsEmpty, resizeLoss } from './resize'
import { NO_SELECTION, useMaze } from './store'
import type { MazeDoc, Side } from './types'
import { FIT_EVENT, useMazeUi } from './ui'

export const AUTO_APPLY_MS = 1500

/**
 * Once the switch is on and the document has been quiet for `ms`, apply it to 3D.
 * Never while an apply is in flight, a gesture runs, validation is pending, or the document has rule errors; a document
 * whose apply failed is not retried until it changes again. Returns the unsubscribe function.
 */
export function bindAutoApply(ms = AUTO_APPLY_MS): () => void {
  let timer: ReturnType<typeof setTimeout> | null = null
  let editedDoc: MazeDoc | null = null
  let editedAt = 0
  let tried: MazeDoc | null = null
  const clear = () => {
    if (timer) clearTimeout(timer)
    timer = null
  }
  const ready = (st: ReturnType<typeof useMaze.getState>): MazeDoc | null => {
    const doc = st.hist?.present ?? null
    if (!doc || !st.autoApply || doc === st.applied || doc === tried) return null
    if (st.pendingApply || st.gestureBase || st.validating || st.issuesFor !== doc) return null
    return st.issues.some((i) => i.severity === 'error') ? null : doc
  }
  const check = () => {
    clear()
    const st = useMaze.getState()
    const doc = st.hist?.present ?? null
    if (doc !== editedDoc) {
      editedDoc = doc
      editedAt = Date.now()
    }
    if (!ready(st)) return
    timer = setTimeout(() => {
      timer = null
      const d = ready(useMaze.getState())
      if (!d) return
      tried = d
      void applyToArena()
    }, Math.max(0, ms - (Date.now() - editedAt)))
  }
  const off = useMaze.subscribe(check)
  check()
  return () => {
    off()
    clear()
  }
}

/** Resize the grid; removing lines that hold content asks first and names what is lost. One undo step. */
export function requestResize(side: Side, delta: number): void {
  const doc = useMaze.getState().hist?.present
  if (!doc || !canResize(doc, side, delta)) return
  const run = () => {
    const st = useMaze.getState()
    st.dispatch({ type: 'resize', side, delta })
    st.select({ ...NO_SELECTION, level: st.level })
    window.dispatchEvent(new Event(FIT_EVENT))
  }
  const loss = delta < 0 ? resizeLoss(doc, side, -delta) : null
  if (!loss || lossIsEmpty(loss)) return run()
  const name = { N: 'top', S: 'bottom', W: 'left', E: 'right' }[side]
  const n = -delta
  useMazeUi.getState().setConfirm({
    title: `Remove ${n} ${side === 'N' || side === 'S' ? 'row' : 'column'}${n > 1 ? 's' : ''} at the ${name} edge?`,
    description: `This deletes ${describeLoss(loss)}. You can undo it with Ctrl+Z.`,
    confirmLabel: 'Remove',
    run,
  })
}
