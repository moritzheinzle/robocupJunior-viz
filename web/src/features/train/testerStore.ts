import { create } from 'zustand'
import { DEFAULT_PERTURB, type ErrorFilter, type Perturb, type PredictResponse, NO_FILTER } from './model'

interface TesterState {
  model: string | null
  source: 'sample' | 'upload'
  dataset: string | null
  classFilter: string
  page: number
  sampleId: number | null
  uploadUrl: string | null
  uploadName: string
  perturb: Perturb
  result: PredictResponse | null
  busy: boolean
  error: string | null
  evalJobId: string | null
  evalDataset: string | null
  confThresh: number
  errFilter: ErrorFilter
  set: (p: Partial<TesterState>) => void
}

export const useTester = create<TesterState>((set) => ({
  model: null,
  source: 'sample',
  dataset: null,
  classFilter: '',
  page: 0,
  sampleId: null,
  uploadUrl: null,
  uploadName: '',
  perturb: DEFAULT_PERTURB,
  result: null,
  busy: false,
  error: null,
  evalJobId: null,
  evalDataset: null,
  confThresh: 0.55,
  errFilter: NO_FILTER,
  set: (p) => set(p),
}))
