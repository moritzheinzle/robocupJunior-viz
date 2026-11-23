import { create } from 'zustand'
import { navigate } from 'wouter/use-browser-location'
import { captureVictim, startGeneration } from './api'
import { datasetName } from './model'
import { getPath, settingsQuery } from '../../api/queries/settings'
import { queryClient } from '../../api/queryClient'
import { pushCapture, type CaptureEntry } from './model'

interface DataState {
  /** Newest first, built from `data.victim` frames (so a re-subscribe after a tab switch fills it again). */
  history: CaptureEntry[]
  capturing: boolean
  /** The dataset generation job the Generate tab follows. */
  genJobId: string | null
  /** Dataset name the followed job writes to. */
  genName: string | null
  push: (e: CaptureEntry) => void
  setGenJob: (id: string | null, name?: string | null) => void
}

export const useData = create<DataState>((set) => ({
  history: [],
  capturing: false,
  genJobId: null,
  genName: null,
  push: (e) => set((s) => ({ history: pushCapture(s.history, e) })),
  setGenJob: (genJobId, genName = null) => set({ genJobId, genName }),
}))

/** One capture at a time; a click while one is in flight is ignored. */
export async function capture(seed?: number): Promise<void> {
  if (useData.getState().capturing) return
  useData.setState({ capturing: true })
  try {
    await captureVictim(seed)
  } finally {
    useData.setState({ capturing: false })
  }
}

/** Start a generation with the saved `data.generate` settings and follow it on the Generate tab. */
export async function runGeneration(): Promise<void> {
  const out = String(getPath(queryClient.getQueryData(settingsQuery.queryKey), 'data.generate.out_dir') ?? '')
  const job = await startGeneration()
  if (!job) return
  useData.getState().setGenJob(job.id, datasetName(out))
  navigate('/data/generate')
}
