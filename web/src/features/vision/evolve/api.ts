import { useQuery } from '@tanstack/react-query'
import { toast } from '../../../ds'
import { api } from '../../../api/client'
import type { components } from '../../../api/client'
import { queryClient } from '../../../api/queryClient'
import type { Result } from '../editor'
import { run } from '../api'
import type { TabDetail } from '../model'
import { candidateKey, type BenchmarkRequest, type EvolveConfig, type EvolveDetail, type EvolveSessionSummary } from './model'

export type JobInfo = components['schemas']['JobInfo']
export type BenchmarkBuild = components['schemas']['BenchmarkBuild']
export type BenchmarkList = components['schemas']['BenchmarkList']
export type PresetSaved = components['schemas']['PresetSaved']
export type PreviewState = components['schemas']['PreviewState']

const job = (job_id: string) => ({ params: { path: { job_id } } })
const cand = (job_id: string, k: string) => ({ params: { path: { job_id, k } } })

// -- queries -----------------------------------------------------------------------------------------------------

export const backendsQuery = {
  queryKey: ['evolve', 'backends'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/evolve/backends')
    if (error || !data) throw new Error('failed to load the evolution backends')
    return data
  },
  staleTime: Infinity,
}
export const useBackends = () => useQuery(backendsQuery)

export const benchmarksQuery = {
  queryKey: ['evolve', 'benchmarks'] as const,
  queryFn: async (): Promise<BenchmarkList> => {
    const { data, error } = await api.GET('/api/evolve/benchmarks')
    if (error || !data) throw new Error('failed to load benchmarks')
    return data
  },
  staleTime: 2_000,
}
export const useBenchmarks = () => useQuery(benchmarksQuery)
export const refreshBenchmarks = () => queryClient.invalidateQueries({ queryKey: benchmarksQuery.queryKey })

/** One benchmark with its sample list (label, holdout, ground-truth box). 404 -> null (evicted or never built). */
export const useBenchmarkInfo = (id: string | null) =>
  useQuery({
    queryKey: ['evolve', 'benchmark', id] as const,
    enabled: !!id,
    staleTime: 30_000,
    retry: false,
    queryFn: async () => {
      const { data } = await api.GET('/api/evolve/benchmarks/{benchmark_id}', { params: { path: { benchmark_id: id! } } })
      return data ?? null
    },
  })

// -- benchmarks --------------------------------------------------------------------------------------------------

export const buildBenchmark = (body: BenchmarkRequest): Promise<Result<BenchmarkBuild>> =>
  run<BenchmarkBuild>(() => api.POST('/api/evolve/benchmarks', { body }))

export async function deleteBenchmark(id: string): Promise<boolean> {
  const r = await run(() => api.DELETE('/api/evolve/benchmarks/{benchmark_id}', { params: { path: { benchmark_id: id } } }))
  void refreshBenchmarks()
  void queryClient.invalidateQueries({ queryKey: ['evolve', 'benchmark', id] })
  if (!r.ok && r.status !== 404) toast.error(r.errors[0])
  return r.ok
}

// -- evolution ---------------------------------------------------------------------------------------------------

export const startEvolve = (config: EvolveConfig, benchmark_id: string, seed_tab: string | null, name: string | null): Promise<Result<JobInfo>> =>
  run<JobInfo>(() => api.POST('/api/evolve', { body: { config, benchmark_id, seed_tab, name } }))

export const listSessions = (): Promise<Result<{ sessions: EvolveSessionSummary[] }>> =>
  run<{ sessions: EvolveSessionSummary[] }>(() => api.GET('/api/evolve'))

export const getDetail = (id: string): Promise<Result<EvolveDetail>> => run<EvolveDetail>(() => api.GET('/api/evolve/{job_id}', job(id)))

export type Control = 'pause' | 'resume' | 'stop' | 'burst'

export function control(id: string, what: Control): Promise<Result<EvolveDetail>> {
  switch (what) {
    case 'pause':
      return run<EvolveDetail>(() => api.POST('/api/evolve/{job_id}/pause', job(id)))
    case 'resume':
      return run<EvolveDetail>(() => api.POST('/api/evolve/{job_id}/resume', job(id)))
    case 'stop':
      return run<EvolveDetail>(() => api.POST('/api/evolve/{job_id}/stop', job(id)))
    case 'burst':
      return run<EvolveDetail>(() => api.POST('/api/evolve/{job_id}/burst', { ...job(id), body: { multiplier: 2.5, generations: 3 } }))
  }
}

export const hardCancel = (id: string): Promise<Result<unknown>> => run(() => api.POST('/api/jobs/{job_id}/cancel', job(id)))

/** The newest session, preferring one that still runs (the server keeps finished ones for a while). */
export function pickSession(sessions: readonly EvolveSessionSummary[]): EvolveSessionSummary | null {
  const live = sessions.filter((s) => !['finished', 'stopped', 'cancelled', 'failed'].includes(s.state))
  return live[live.length - 1] ?? sessions[sessions.length - 1] ?? null
}

// -- preview -----------------------------------------------------------------------------------------------------

export const getPreview = (id: string): Promise<Result<PreviewState>> => run<PreviewState>(() => api.GET('/api/evolve/{job_id}/preview', job(id)))

/** `cand` null = follow the champion. */
export const putPreview = (id: string, candidate: number | null, sample: number): Promise<Result<PreviewState>> =>
  run<PreviewState>(() => api.PUT('/api/evolve/{job_id}/preview', { ...job(id), body: { cand: candidate, sample } }))

// -- candidate actions -------------------------------------------------------------------------------------------

export const toVisionNew = (id: string, candidate: number | null, name?: string): Promise<Result<TabDetail>> =>
  run<TabDetail>(() => api.POST('/api/evolve/{job_id}/candidates/{k}/to-vision', { ...cand(id, candidateKey(candidate)), body: { mode: 'new_tab', ...(name ? { name } : {}) } }))

export const toVisionReplace = (id: string, candidate: number | null, target_tab: string, base_rev: number): Promise<Result<TabDetail>> =>
  run<TabDetail>(() => api.POST('/api/evolve/{job_id}/candidates/{k}/to-vision', { ...cand(id, candidateKey(candidate)), body: { mode: 'replace', target_tab, base_rev } }))

export const saveCandidate = (id: string, candidate: number | null, name: string, overwrite: boolean): Promise<Result<PresetSaved>> =>
  run<PresetSaved>(() => api.POST('/api/evolve/{job_id}/candidates/{k}/save', { ...cand(id, candidateKey(candidate)), body: { name, overwrite } }))

/** Download the candidate as C++. Returns an error text, or null on success. */
export async function downloadCpp(id: string, candidate: number | null): Promise<string | null> {
  let res: Response
  try {
    res = await fetch(`/api/evolve/${encodeURIComponent(id)}/candidates/${candidateKey(candidate)}/cpp`, { method: 'POST' })
  } catch {
    return 'C++ export failed: no connection'
  }
  if (res.status === 404) return 'That candidate is no longer available.'
  if (!res.ok) return `C++ export failed (${res.status})`
  const name = /filename="([^"]+)"/.exec(res.headers.get('Content-Disposition') ?? '')?.[1] ?? 'evolved.cpp'
  const url = URL.createObjectURL(await res.blob())
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
  return null
}
