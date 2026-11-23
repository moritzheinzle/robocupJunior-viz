import { useQuery } from '@tanstack/react-query'
import { create } from 'zustand'
import { api } from '../../api/client'
import { toast } from '../../ds'
import { queryClient } from '../../api/queryClient'
import type { BenchmarkResult } from './model'

interface Selection {
  pipelines: string[] | null // null = server defaults (not yet touched)
  mazes: string[]
  lighting: string[]
  maxSimS: number
  set: (p: Partial<Omit<Selection, 'set'>>) => void
}

export const useBenchmarkSelection = create<Selection>((set) => ({
  pipelines: null,
  mazes: [],
  lighting: ['default', 'dim'],
  maxSimS: 30,
  set: (p) => set(p),
}))

export const optionsQuery = {
  queryKey: ['benchmark', 'options'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/benchmark/options')
    if (error || !data) throw new Error('failed to load benchmark options')
    return data
  },
  staleTime: 300_000,
}
export const useBenchmarkOptions = () => useQuery(optionsQuery)

/** Benchmark runs, newest first; polls while a benchmark job is active so a new run appears on its own. */
export const useBenchmarkRuns = (polling: boolean) =>
  useQuery({
    queryKey: ['benchmark', 'runs'] as const,
    staleTime: 0,
    refetchInterval: polling ? 1500 : false,
    queryFn: async () => {
      const { data, error } = await api.GET('/api/runs', { params: { query: { kind: 'benchmark' } } })
      if (error || !data) throw new Error('failed to load runs')
      return data
    },
  })

export const useBenchmarkResult = (runId: string | null) =>
  useQuery({
    queryKey: ['benchmark', 'result', runId] as const,
    enabled: !!runId,
    staleTime: Infinity,
    queryFn: async (): Promise<BenchmarkResult> => {
      const { data, error } = await api.GET('/api/benchmark/{run_id}', { params: { path: { run_id: runId! } } })
      if (error || !data) throw new Error('failed to load the benchmark result')
      return data
    },
  })

function errText(e: unknown, fallback: string): string {
  const d = (e as { detail?: unknown } | undefined)?.detail
  return typeof d === 'string' ? d : fallback
}

export async function startBenchmark(body: { pipelines: string[]; mazes: string[]; lighting: string[]; max_sim_s: number }): Promise<boolean> {
  const { error } = await api.POST('/api/benchmark', { body: { speed: 0.28, cam_hz: 12, ...body } })
  if (error) {
    toast.error(errText(error, 'Could not start the benchmark'))
    return false
  }
  void queryClient.invalidateQueries({ queryKey: ['benchmark', 'runs'] })
  return true
}

export async function cancelBenchmark(jobId: string): Promise<void> {
  await api.POST('/api/jobs/{job_id}/cancel', { params: { path: { job_id: jobId } } })
}
