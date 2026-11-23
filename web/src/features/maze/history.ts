/** Undo/redo over immutable snapshots. Structural sharing keeps 200 snapshots cheap. */
export const HISTORY_CAP = 200

export interface History<T> {
  past: T[]
  present: T
  future: T[]
}

export const initHistory = <T>(present: T): History<T> => ({ past: [], present, future: [] })

/** Record `next` as the new present. A reference-equal value is a no-op. */
export function pushHistory<T>(h: History<T>, next: T): History<T> {
  if (next === h.present) return h
  const past = [...h.past, h.present]
  if (past.length > HISTORY_CAP) past.splice(0, past.length - HISTORY_CAP)
  return { past, present: next, future: [] }
}

export function undoHistory<T>(h: History<T>): History<T> {
  if (!h.past.length) return h
  return { past: h.past.slice(0, -1), present: h.past[h.past.length - 1], future: [h.present, ...h.future] }
}

export function redoHistory<T>(h: History<T>): History<T> {
  if (!h.future.length) return h
  return { past: [...h.past, h.present], present: h.future[0], future: h.future.slice(1) }
}

export const canUndo = (h: History<unknown>): boolean => h.past.length > 0
export const canRedo = (h: History<unknown>): boolean => h.future.length > 0
