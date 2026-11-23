import { create } from 'zustand'

/** Event the canvas listens to for "fit to view" (the view state lives in the component). */
export const FIT_EVENT = 'maze:fit'

/** Dialog state of the Maze section. */
interface MazeUi {
  generatorOpen: boolean
  saveAsOpen: boolean
  preview3d: boolean
  /** Action waiting for the "discard unsaved edits?" confirmation. */
  confirm: { title: string; description: string; confirmLabel: string; run: () => void } | null
  openMenu: boolean
  setGeneratorOpen: (o: boolean) => void
  setSaveAsOpen: (o: boolean) => void
  setPreview3d: (o: boolean) => void
  togglePreview3d: () => void
  setConfirm: (c: MazeUi['confirm']) => void
  setOpenMenu: (o: boolean) => void
}

export const useMazeUi = create<MazeUi>((set) => ({
  generatorOpen: false,
  saveAsOpen: false,
  preview3d: false,
  confirm: null,
  openMenu: false,
  setGeneratorOpen: (generatorOpen) => set({ generatorOpen }),
  setSaveAsOpen: (saveAsOpen) => set({ saveAsOpen }),
  setPreview3d: (preview3d) => set({ preview3d }),
  togglePreview3d: () => set((s) => ({ preview3d: !s.preview3d })),
  setConfirm: (confirm) => set({ confirm }),
  setOpenMenu: (openMenu) => set({ openMenu }),
}))
