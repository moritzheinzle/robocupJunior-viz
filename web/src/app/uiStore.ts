import { create } from 'zustand'

interface UiState {
  paletteOpen: boolean
  helpOpen: boolean
  settingsOpen: boolean
  statsOpen: boolean
  jobsOpen: boolean
  /** Left/right panel visibility; sections read these once they have panels (`[` and `]`). */
  leftPanel: boolean
  rightPanel: boolean
  setPaletteOpen: (o: boolean) => void
  setHelpOpen: (o: boolean) => void
  setSettingsOpen: (o: boolean) => void
  setStatsOpen: (o: boolean) => void
  setJobsOpen: (o: boolean) => void
  toggleLeftPanel: () => void
  toggleRightPanel: () => void
}

export const useUi = create<UiState>((set) => ({
  paletteOpen: false,
  helpOpen: false,
  settingsOpen: false,
  statsOpen: false,
  jobsOpen: false,
  leftPanel: true,
  rightPanel: true,
  setPaletteOpen: (paletteOpen) => set({ paletteOpen }),
  setHelpOpen: (helpOpen) => set({ helpOpen }),
  setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
  setStatsOpen: (statsOpen) => set({ statsOpen }),
  setJobsOpen: (jobsOpen) => set({ jobsOpen }),
  toggleLeftPanel: () => set((s) => ({ leftPanel: !s.leftPanel })),
  toggleRightPanel: () => set((s) => ({ rightPanel: !s.rightPanel })),
}))
