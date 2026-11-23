/**
 * Editor state (zustand, module-level so a draft survives switching sections). The document is client-authoritative
 * while editing; the server only sees it on validate / apply / save.
 */
import { create } from 'zustand'
import { applyAction, levelList, type Action } from './edit'
import { HISTORY_CAP, initHistory, pushHistory, redoHistory, undoHistory, type History } from './history'
import type { Hit } from './hit'
import type { Cell, IssueDto, MazeDoc } from './types'
import { DEFAULT_RINGS, type RingValue, type VictimKind } from './victims'

export type Tool = 'select' | 'wall' | 'paint' | 'victim' | 'start' | 'checkpoint' | 'ramp' | 'feature' | 'erase'
export type FeatureKind = 'cylinder' | 'box' | 'bump' | 'debris' | 'hazard'
export type PaintSurface = 'standard' | 'silver' | 'blue' | 'black' | 'red'

export interface Selection {
  level: number
  tiles: Cell[]
  victim: string | null
}
export const NO_SELECTION: Selection = { level: 0, tiles: [], victim: null }

export interface Pulse {
  level: number
  col: number
  row: number
  at: number
}

interface MazeEditor {
  hist: History<MazeDoc> | null
  /** Document at the start of the running gesture (a drag is one undo step). */
  gestureBase: MazeDoc | null
  /** What the server holds for this editor: last loaded or saved document, and the one last applied to the 3D scene. */
  saved: MazeDoc | null
  applied: MazeDoc | null
  /** The document of an apply request in flight; it becomes `applied` when `maze.changed` arrives. */
  pendingApply: MazeDoc | null
  path: string | null
  rev: number | null
  /** Bumps on every `load`, so the canvas refits to the new maze. */
  loadId: number

  tool: Tool
  surface: PaintSurface
  victimKind: VictimKind
  rings: RingValue[]
  ringCount: number
  feature: FeatureKind
  /** Opt-in: apply valid edits to 3D after a quiet period. Off by default; persisted. */
  autoApply: boolean
  level: number
  selection: Selection
  hover: Hit | null
  issues: IssueDto[]
  issuesFor: MazeDoc | null
  validating: boolean
  pulse: Pulse | null

  load: (doc: MazeDoc, meta?: { path?: string | null; rev?: number | null; applied?: boolean; saved?: boolean }) => void
  dispatch: (a: Action) => void
  begin: () => void
  end: () => void
  undo: () => void
  redo: () => void
  setTool: (t: Tool) => void
  setSurface: (s: PaintSurface) => void
  setVictimKind: (k: VictimKind) => void
  setRings: (r: RingValue[]) => void
  setRingCount: (n: number) => void
  setFeature: (f: FeatureKind) => void
  setAutoApply: (on: boolean) => void
  setLevel: (l: number) => void
  select: (s: Selection) => void
  setHover: (h: Hit | null) => void
  setIssues: (doc: MazeDoc, issues: IssueDto[]) => void
  setValidating: (v: boolean) => void
  pulseTile: (level: number, col: number, row: number) => void
  markApplying: (doc: MazeDoc) => void
  markApplied: (doc?: MazeDoc | null) => void
  markSaved: (doc: MazeDoc, path: string | null) => void
}

const KEY = 'rcj.maze.ui'
function loadUi(): Partial<Pick<MazeEditor, 'tool' | 'surface' | 'victimKind' | 'feature' | 'autoApply'>> {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? '{}')
  } catch {
    return {}
  }
}

const present = (s: MazeEditor): MazeDoc | null => s.hist?.present ?? null

/** Drop selection parts that no longer exist in `doc`. */
function pruneSelection(sel: Selection, doc: MazeDoc): Selection {
  const victim = sel.victim && doc.victims.some((v) => v.id === sel.victim) ? sel.victim : null
  const level = levelList(doc).includes(sel.level) ? sel.level : 0
  return victim === sel.victim && level === sel.level ? sel : { ...sel, level, victim }
}

export const useMaze = create<MazeEditor>((set, get) => {
  const ui = loadUi()
  const persist = () => {
    const { tool, surface, victimKind, feature, autoApply } = get()
    try {
      localStorage.setItem(KEY, JSON.stringify({ tool, surface, victimKind, feature, autoApply }))
    } catch {
      /* ignore */
    }
  }
  const upd = (p: Partial<MazeEditor>) => {
    set(p)
    persist()
  }
  return {
    hist: null,
    gestureBase: null,
    saved: null,
    applied: null,
    pendingApply: null,
    path: null,
    rev: null,
    loadId: 0,
    tool: ui.tool ?? 'select',
    surface: ui.surface ?? 'standard',
    victimKind: ui.victimKind ?? 'happy',
    rings: [...DEFAULT_RINGS],
    ringCount: 5,
    feature: ui.feature ?? 'cylinder',
    autoApply: ui.autoApply === true,
    level: 0,
    selection: NO_SELECTION,
    hover: null,
    issues: [],
    issuesFor: null,
    validating: false,
    pulse: null,

    load: (doc, meta = {}) =>
      set((s) => ({
        loadId: s.loadId + 1,
        hist: initHistory(doc),
        gestureBase: null,
        saved: meta.saved === false ? null : doc,
        applied: meta.applied === false ? null : doc,
        pendingApply: null,
        path: meta.path ?? null,
        rev: meta.rev ?? null,
        level: 0,
        selection: NO_SELECTION,
        issues: [],
        issuesFor: null,
      })),

    dispatch: (a) => {
      const h = get().hist
      if (!h) return
      const next = applyAction(h.present, a)
      if (next === h.present) return
      set((s) => ({
        hist: s.gestureBase ? { ...h, present: next } : pushHistory(h, next),
        selection: pruneSelection(s.selection, next),
        level: levelList(next).includes(s.level) ? s.level : 0,
      }))
    },
    begin: () => {
      const d = present(get())
      if (d && !get().gestureBase) set({ gestureBase: d })
    },
    end: () => {
      const { hist, gestureBase } = get()
      if (!hist || !gestureBase) return
      if (hist.present === gestureBase) {
        set({ gestureBase: null })
        return
      }
      const past = [...hist.past, gestureBase]
      if (past.length > HISTORY_CAP) past.splice(0, past.length - HISTORY_CAP)
      set({ hist: { past, present: hist.present, future: [] }, gestureBase: null })
    },
    undo: () => {
      const h = get().hist
      if (!h || get().gestureBase) return
      const n = undoHistory(h)
      if (n !== h) set((s) => ({ hist: n, selection: pruneSelection(s.selection, n.present), level: levelList(n.present).includes(s.level) ? s.level : 0 }))
    },
    redo: () => {
      const h = get().hist
      if (!h || get().gestureBase) return
      const n = redoHistory(h)
      if (n !== h) set((s) => ({ hist: n, selection: pruneSelection(s.selection, n.present), level: levelList(n.present).includes(s.level) ? s.level : 0 }))
    },
    setTool: (tool) => upd({ tool }),
    setSurface: (surface) => upd({ surface }),
    setVictimKind: (victimKind) => upd({ victimKind }),
    setRings: (rings) => set({ rings }),
    setRingCount: (ringCount) => set({ ringCount: Math.min(5, Math.max(1, ringCount)) }),
    setFeature: (feature) => upd({ feature }),
    setAutoApply: (autoApply) => upd({ autoApply }),
    setLevel: (level) => set({ level, selection: { ...NO_SELECTION, level } }),
    select: (selection) => set({ selection }),
    setHover: (hover) => set({ hover }),
    setIssues: (doc, issues) => set({ issues, issuesFor: doc, validating: false }),
    setValidating: (validating) => set({ validating }),
    pulseTile: (level, col, row) => set({ pulse: { level, col, row, at: performance.now() } }),
    markApplying: (doc) => set({ pendingApply: doc }),
    markApplied: (doc) => set((s) => ({ applied: doc ?? s.pendingApply ?? s.applied, pendingApply: null })),
    markSaved: (doc, path) => set({ saved: doc, path }),
  }
})

export const selectDoc = (s: MazeEditor): MazeDoc | null => s.hist?.present ?? null
/** Differs from what the 3D scene shows. */
export const selectDirty = (s: MazeEditor): boolean => !!s.hist && s.hist.present !== s.applied
/** Differs from the last loaded or saved file. */
export const selectUnsaved = (s: MazeEditor): boolean => !!s.hist && s.hist.present !== s.saved
export const selectCanUndo = (s: MazeEditor): boolean => !!s.hist && s.hist.past.length > 0 && !s.gestureBase
export const selectCanRedo = (s: MazeEditor): boolean => !!s.hist && s.hist.future.length > 0 && !s.gestureBase

