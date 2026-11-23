import { create } from 'zustand'

export type ViewMode = '3d' | '2d' | 'split'
export type InspectorTab = 'drive' | 'scene' | 'lights' | 'lens'
export const VIEW_MODES: ViewMode[] = ['3d', '2d', 'split']

interface ArenaUi {
  view: ViewMode
  cams: boolean
  /** Draw detection boxes on the camera frames. */
  detections: boolean
  tab: InspectorTab
  setView: (v: ViewMode) => void
  cycleView: () => void
  toggleCams: () => void
  toggleDetections: () => void
  setTab: (t: InspectorTab) => void
}

const KEY = 'rcj.arena.ui'

function load(): Partial<ArenaUi> {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? '{}') as Partial<ArenaUi>
  } catch {
    return {}
  }
}

export const useArena = create<ArenaUi>((set, get) => {
  const init = load()
  const persist = () => {
    const { view, cams, detections, tab } = get()
    try {
      localStorage.setItem(KEY, JSON.stringify({ view, cams, detections, tab }))
    } catch {
      /* ignore */
    }
  }
  const upd = (p: Partial<ArenaUi>) => {
    set(p)
    persist()
  }
  return {
    view: init.view && VIEW_MODES.includes(init.view) ? init.view : '3d',
    cams: init.cams ?? true,
    detections: init.detections ?? true,
    tab: init.tab ?? 'drive',
    setView: (view) => upd({ view }),
    cycleView: () => upd({ view: VIEW_MODES[(VIEW_MODES.indexOf(get().view) + 1) % VIEW_MODES.length] }),
    toggleCams: () => upd({ cams: !get().cams }),
    toggleDetections: () => upd({ detections: !get().detections }),
    setTab: (tab) => upd({ tab }),
  }
})
