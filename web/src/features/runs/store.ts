import { create } from 'zustand'
import { toggleSelected } from './model'

export const KNOWN_KINDS = ['dataset', 'train', 'eval', 'evolve', 'deploy', 'benchmark']

interface RunsUi {
  /** Runs ticked for compare, in the order they were ticked (that order is the line style order). */
  selected: string[]
  /** Search string of the list the user came from, so "back" restores the filters. */
  listSearch: string
  /** Kinds and tags seen so far: the filter menus keep options that the current filter hides. */
  kinds: string[]
  tags: string[]
  /** Bumped by the palette command; the detail view opens its delete dialog on change. */
  deleteTick: number
  toggle: (id: string) => boolean
  setSelected: (ids: string[]) => void
  setListSearch: (s: string) => void
  learn: (kinds: string[], tags: string[]) => void
}

const merge = (a: string[], b: string[]): string[] => {
  const s = new Set([...a, ...b])
  return s.size === a.length ? a : [...s].sort()
}

export const useRunsUi = create<RunsUi>((set, get) => ({
  selected: [],
  listSearch: '',
  kinds: KNOWN_KINDS,
  tags: [],
  deleteTick: 0,
  toggle: (id) => {
    const r = toggleSelected(get().selected, id)
    if (!r.rejected) set({ selected: r.selected })
    return !r.rejected
  },
  setSelected: (selected) => set({ selected }),
  setListSearch: (listSearch) => set({ listSearch }),
  learn: (kinds, tags) => {
    const k = merge(get().kinds, kinds)
    const t = merge(get().tags, tags)
    if (k !== get().kinds || t !== get().tags) set({ kinds: k, tags: t })
  },
}))
