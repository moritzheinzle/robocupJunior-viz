import { useQuery } from '@tanstack/react-query'
import { toast } from '../../../ds'
import { api } from '../../../api/client'
import type { components } from '../../../api/client'
import { queryClient } from '../../../api/queryClient'
import { isActive, type JobInfo } from '../../jobs/jobs'
import { artifactUrl, rowsFromMetrics, victimsFromResult } from './model'
import { useEvalUi, type EvalConfig } from './evalStore'

export type ComboInfo = components['schemas']['EvalComboInfo']
export type RunRecord = components['schemas']['RunRecord']

export const combosQuery = {
  queryKey: ['eval', 'combos'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/eval/combos')
    if (error || !data) throw new Error('failed to load eval combos')
    return data.combos
  },
  staleTime: 60_000,
}
export const useEvalCombos = () => useQuery(combosQuery)

export const runsQuery = {
  queryKey: ['eval', 'runs'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/runs', { params: { query: { kind: 'eval' } } })
    if (error || !data) throw new Error('failed to load runs')
    return data
  },
  staleTime: 0,
}

/** Eval runs, newest first. Polls while an eval job is active so a new run appears on its own. */
export const useEvalRuns = (polling: boolean) => useQuery({ ...runsQuery, refetchInterval: polling ? 1500 : false })

/** Combo rows of one run; polls while its job is still producing results. */
export const useEvalRows = (runId: string | null, polling: boolean) =>
  useQuery({
    queryKey: ['eval', 'rows', runId] as const,
    enabled: !!runId,
    staleTime: 0,
    refetchInterval: polling ? 1000 : false,
    queryFn: async () => {
      const { data, error } = await api.GET('/api/runs/{run_id}/metrics', { params: { path: { run_id: runId! } } })
      if (error || !data) throw new Error('failed to load metrics')
      return rowsFromMetrics(data.metrics)
    },
  })

/** Per-victim breakdown of one combo (`combos/<slug>/result.json`; written before its metrics row). */
export const useComboVictims = (runId: string | null, slug: string | null) =>
  useQuery({
    queryKey: ['eval', 'victims', runId, slug] as const,
    enabled: !!runId && !!slug,
    staleTime: 60_000,
    queryFn: async () => {
      const res = await fetch(artifactUrl(runId!, `combos/${slug}/result.json`))
      if (!res.ok) throw new Error('no result file')
      return victimsFromResult(await res.json())
    },
  })

/** The running eval job, if any (any client may have started it). */
export const activeEvalJob = (jobs: readonly JobInfo[]): JobInfo | undefined => jobs.find((j) => j.kind === 'eval' && isActive(j))

/** Palette: cancel the running evaluation, if any. */
export async function stopActiveEval(): Promise<void> {
  const job = activeEvalJob((await api.GET('/api/jobs')).data ?? [])
  if (!job) return void toast.error('No evaluation is running')
  await stopEval(job.id)
}

function errText(e: unknown, fallback: string): string {
  const d = (e as { detail?: unknown } | undefined)?.detail
  return typeof d === 'string' ? d : fallback
}

/** Combos to run: the user's selection, or the server defaults before the first edit. */
export function effectiveSelection(cfg: Pick<EvalConfig, 'selected'>, combos: readonly ComboInfo[]): string[] {
  const ids = new Set(combos.map((c) => c.id))
  const sel = cfg.selected ?? combos.filter((c) => c.default_enabled).map((c) => c.id)
  return sel.filter((id) => ids.has(id))
}

export async function startEval(): Promise<boolean> {
  const cfg = useEvalUi.getState()
  const combos = await queryClient.fetchQuery(combosQuery)
  const sel = effectiveSelection(cfg, combos)
  if (!sel.length) {
    toast.error('Select at least one pipeline')
    return false
  }
  const { error } = await api.POST('/api/eval', {
    body: { combos: sel, max_sim_s: cfg.maxSimS, speed: cfg.speed, cam_hz: cfg.camHz },
  })
  if (error) {
    toast.error(errText(error, 'Could not start the evaluation'))
    return false
  }
  void queryClient.invalidateQueries({ queryKey: ['eval', 'runs'] })
  return true
}

export async function stopEval(jobId: string): Promise<void> {
  await api.POST('/api/jobs/{job_id}/cancel', { params: { path: { job_id: jobId } } })
}

export async function loadReplay(runId: string, combo: string): Promise<boolean> {
  const { error } = await api.POST('/api/arena/replay/from-run', { body: { run_id: runId, combo, play: true } })
  if (error) {
    toast.error(errText(error, 'Could not load the replay'))
    return false
  }
  return true
}

export async function jumpToPose(p: { x: number; y: number; z: number; yaw: number }): Promise<void> {
  const { error } = await api.POST('/api/arena/robot/pose', { body: p })
  if (error) toast.error(errText(error, 'Could not move the robot'))
}

/** Palette: replay of the best combo of the newest finished eval run. */
export async function loadLastReplay(): Promise<void> {
  const runs = await queryClient.fetchQuery({ ...runsQuery, staleTime: 0 })
  const run = runs.find((r) => r.status === 'succeeded' && r.summary?.best)
  if (!run) {
    toast.error('No finished evaluation run yet')
    return
  }
  if (await loadReplay(run.id, String(run.summary.best))) toast.success(`Replay: ${String(run.summary.best)}`)
}
