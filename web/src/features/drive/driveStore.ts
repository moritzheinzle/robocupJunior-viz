import { create } from 'zustand'

const KEY = 'rcj.drive.dock'

function load(): boolean {
  try {
    return (JSON.parse(localStorage.getItem(KEY) ?? '{}') as { expanded?: boolean }).expanded === true
  } catch {
    return false
  }
}

function save(expanded: boolean): void {
  try {
    localStorage.setItem(KEY, JSON.stringify({ expanded }))
  } catch {
    /* storage unavailable */
  }
}

interface DriveStore {
  /** Drive mode. Never persisted: every reload starts with it off. */
  on: boolean
  /** Dock shows the camera and pose (persisted). Collapsed it is a small pill with no stream subscription. */
  expanded: boolean
  setOn: (on: boolean) => void
  toggle: () => void
  setExpanded: (e: boolean) => void
}

export const useDrive = create<DriveStore>((set, get) => ({
  on: false,
  expanded: load(),
  // Turning drive mode on opens the camera view so the robot can be seen from any section.
  setOn: (on) => {
    set(on ? { on, expanded: true } : { on })
    if (on) save(true)
  },
  toggle: () => get().setOn(!get().on),
  setExpanded: (expanded) => {
    set({ expanded })
    save(expanded)
  },
}))
