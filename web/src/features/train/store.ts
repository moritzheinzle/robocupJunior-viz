import { create } from 'zustand'
import { navigate } from 'wouter/use-browser-location'
import { startTraining } from './api'

interface TrainState {
  /** Training job the Train tab follows (a started one; else the newest train job on the `jobs` topic). */
  jobId: string | null
  /** Run shown when the user picked an older run (null = follow the latest). */
  pickedRunId: string | null
  setJob: (id: string | null) => void
  pickRun: (id: string | null) => void
}

export const useTrain = create<TrainState>((set) => ({
  jobId: null,
  pickedRunId: null,
  setJob: (jobId) => set({ jobId, pickedRunId: null }),
  pickRun: (pickedRunId) => set({ pickedRunId }),
}))

/** Start training with the saved settings and follow it. */
export async function runTraining(): Promise<void> {
  const job = await startTraining()
  if (!job) return
  useTrain.getState().setJob(job.id)
  navigate('/train/train')
}
