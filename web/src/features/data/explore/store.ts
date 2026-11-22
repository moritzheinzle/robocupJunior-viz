import { create } from 'zustand'
import type { DatasetInfo } from '../model'
import type { ViewSize } from './gridMath'
import { clampSelection, emptySelection, type Selection } from './selection'

const LS_DATASET = 'rcj.explore.dataset'
const LS_VIEW = 'rcj.explore.view'

function read(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}
function write(key: string, v: string): void {
  try {
    localStorage.setItem(key, v)
  } catch {
    /* storage unavailable */
  }
}

const initialView = (): ViewSize => {
  const v = read(LS_VIEW)
  return v === 'S' || v === 'M' || v === 'L' ? v : 'M'
}

interface ExploreState {
  dataset: string | null
  /** Class filter (empty = all classes). */
  classes: string[]
  /** Applied (debounced) search text. */
  q: string
  view: ViewSize
  sel: Selection
  /** Summary of the open dataset (from the dataset list query). */
  info: DatasetInfo | null
  /** Samples matching the filter. */
  total: number
  cols: number
  /** Position shown in the large view, or null. */
  detail: number | null
  /** Positions waiting for the delete confirm dialog. */
  confirmDelete: number[] | null
  /** A mutation is in flight (keys are ignored meanwhile). */
  busy: boolean
  /** Revision produced by our own last mutation: a different rev arriving later is an external change. */
  ownRev: string | null
  setDataset: (name: string | null) => void
  setClasses: (c: string[]) => void
  setQ: (q: string) => void
  setView: (v: ViewSize) => void
  setSel: (s: Selection) => void
  setInfo: (i: DatasetInfo | null) => void
  setTotal: (t: number) => void
  setCols: (c: number) => void
  setDetail: (p: number | null) => void
  setConfirmDelete: (p: number[] | null) => void
  setBusy: (b: boolean) => void
  setOwnRev: (r: string | null) => void
}

export const useExplore = create<ExploreState>((set, get) => ({
  dataset: read(LS_DATASET),
  classes: [],
  q: '',
  view: initialView(),
  sel: emptySelection,
  info: null,
  total: 0,
  cols: 1,
  detail: null,
  confirmDelete: null,
  busy: false,
  ownRev: null,
  setDataset: (dataset) => {
    if (dataset === get().dataset) return
    if (dataset) write(LS_DATASET, dataset)
    set({ dataset, classes: [], q: '', sel: emptySelection, info: null, total: 0, detail: null, ownRev: null })
  },
  setClasses: (classes) => set({ classes, sel: emptySelection, detail: null }),
  setQ: (q) => set({ q, sel: emptySelection, detail: null }),
  setView: (view) => {
    write(LS_VIEW, view)
    set({ view })
  },
  setSel: (sel) => set({ sel }),
  setInfo: (info) => set({ info }),
  setTotal: (total) => set((s) => ({ total, sel: clampSelection(s.sel, total) })),
  setCols: (cols) => set({ cols }),
  setDetail: (detail) => set({ detail }),
  setConfirmDelete: (confirmDelete) => set({ confirmDelete }),
  setBusy: (busy) => set({ busy }),
  setOwnRev: (ownRev) => set({ ownRev }),
}))

/** Sorted class filter as the cache/URL key. */
export const classesKey = (c: readonly string[]): string => [...c].sort().join(',')
