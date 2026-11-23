import { create } from 'zustand'
import type { DeployForm, PowerAction } from './model'

interface RobotState {
  deployForm: DeployForm
  setDeployForm: (p: Partial<DeployForm>) => void
  /** Deploy job the Deploy tab follows (a started one; else the newest deploy job). */
  deployJobId: string | null
  setDeployJob: (id: string | null) => void
  /** Calibration job the Calibrate tab follows. */
  calibJobId: string | null
  setCalibJob: (id: string | null) => void
  /** Run the user picked for the calibration result (null = the newest). */
  pickedCalibRun: string | null
  pickCalibRun: (id: string | null) => void
  /** Auto-capture is on. It is switched off when the Calibrate tab unmounts and on any capture error. */
  autoCapture: boolean
  setAutoCapture: (on: boolean) => void
  /** A confirm dialog asked for by a command (palette, hotkey): the screen renders and owns the dialog. */
  powerAction: PowerAction | null
  askPower: (a: PowerAction | null) => void
  confirmClear: boolean
  askClear: (v: boolean) => void
}

export const useRobot = create<RobotState>((set) => ({
  deployForm: { targets: ['model'], model: '', tab: '' },
  setDeployForm: (p) => set((s) => ({ deployForm: { ...s.deployForm, ...p } })),
  deployJobId: null,
  setDeployJob: (deployJobId) => set({ deployJobId }),
  calibJobId: null,
  setCalibJob: (calibJobId) => set({ calibJobId, pickedCalibRun: null }),
  pickedCalibRun: null,
  pickCalibRun: (pickedCalibRun) => set({ pickedCalibRun }),
  autoCapture: false,
  setAutoCapture: (autoCapture) => set({ autoCapture }),
  powerAction: null,
  askPower: (powerAction) => set({ powerAction }),
  confirmClear: false,
  askClear: (confirmClear) => set({ confirmClear }),
}))
