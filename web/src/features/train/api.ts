import { useQuery } from '@tanstack/react-query'
import { toast } from '../../ds'
import { api } from '../../api/client'
import { queryClient } from '../../api/queryClient'
import { refreshSettings, settingsQuery } from '../../api/queries/settings'
import { socket } from '../../ws/socket'
import { useEffect, useRef, useState } from 'react'
import { isActive, type JobInfo } from '../jobs/jobs'
import { mergeMetrics, parseDetail, type MetricRow, type RunRecord, type TrainDetail, type TrainSettings } from './model'

function detailOf(error: unknown): string {
  const d = (error as { detail?: unknown } | undefined)?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d) && d.length) return String((d[0] as { msg?: unknown }).msg ?? '')
  return ''
}

export const archsQuery = {
  queryKey: ['train', 'archs'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/train/archs')
    if (error || !data) throw new Error('failed to load architectures')
    return data.archs
  },
  staleTime: Infinity,
}
export const useArchs = () => useQuery(archsQuery)

export const trainPresetsQuery = {
  queryKey: ['train', 'presets'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/train/presets')
    if (error || !data) throw new Error('failed to load presets')
    return data.presets.map((p) => p.name)
  },
  staleTime: 30_000,
}
export const useTrainPresets = () => useQuery(trainPresetsQuery)

export async function saveTrainPreset(name: string): Promise<boolean> {
  const { data, error } = await api.POST('/api/train/presets', { body: { name } })
  if (!data) {
    toast.error(detailOf(error) || 'Could not save preset')
    return false
  }
  queryClient.setQueryData(trainPresetsQuery.queryKey, data.presets.map((p) => p.name))
  toast.success(`Saved preset "${name}"`)
  return true
}

export async function applyTrainPreset(name: string): Promise<void> {
  const { data, error } = await api.POST('/api/train/presets/{name}/apply', { params: { path: { name } } })
  if (!data) return void toast.error(detailOf(error) || 'Could not apply preset')
  const cur = queryClient.getQueryData<{ train: TrainSettings }>(settingsQuery.queryKey)
  if (cur) queryClient.setQueryData(settingsQuery.queryKey, { ...cur, train: data })
  else void refreshSettings()
}

export async function deleteTrainPreset(name: string): Promise<void> {
  const { data, error } = await api.DELETE('/api/train/presets/{name}', { params: { path: { name } } })
  if (!data) return void toast.error(detailOf(error) || 'Could not delete preset')
  queryClient.setQueryData(trainPresetsQuery.queryKey, data.presets.map((p) => p.name))
}

/** Start training with the saved `train` settings. */
export async function startTraining(): Promise<JobInfo | null> {
  const { data, error } = await api.POST('/api/train')
  if (!data) {
    toast.error(detailOf(error) || 'Could not start training')
    return null
  }
  void queryClient.invalidateQueries({ queryKey: ['train', 'runs'] })
  return data
}

export const trainRunsQuery = {
  queryKey: ['train', 'runs'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/runs', { params: { query: { kind: 'train' } } })
    if (error || !data) throw new Error('failed to load train runs')
    return data
  },
  staleTime: 0,
}

/** Polling stops when the job ends, so fetch once more: the last poll may predate the run's final status. */
function useRefetchWhenDone(queryKey: readonly unknown[], active: boolean): void {
  const wasActive = useRef(active)
  useEffect(() => {
    if (wasActive.current && !active) void queryClient.invalidateQueries({ queryKey })
    wasActive.current = active
  }, [queryKey, active])
}

export function useTrainRuns(polling: boolean) {
  useRefetchWhenDone(trainRunsQuery.queryKey, polling)
  return useQuery({ ...trainRunsQuery, refetchInterval: polling ? 2000 : false })
}

export const useRun = (runId: string | null) =>
  useQuery({
    queryKey: ['train', 'run', runId] as const,
    enabled: !!runId,
    refetchInterval: (q: { state: { data?: RunRecord } }) => (q.state.data?.status === 'running' ? 1500 : false),
    queryFn: async (): Promise<RunRecord> => {
      const { data, error } = await api.GET('/api/runs/{run_id}', { params: { path: { run_id: runId! } } })
      if (error || !data) throw new Error('failed to load run')
      return data
    },
  })

/** A JSON artifact of a run (`confusion.json`, `per_class.json`, `errors.json`, ...). */
export const useArtifact = <T>(runId: string | null, name: string, ready: boolean, parse: (v: unknown) => T) =>
  useQuery({
    queryKey: ['train', 'artifact', runId, name] as const,
    enabled: !!runId && ready,
    staleTime: 60_000,
    queryFn: async (): Promise<T> => {
      const res = await fetch(`/api/runs/${runId}/artifacts/${name}`)
      if (!res.ok) throw new Error(`no ${name}`)
      return parse(await res.json())
    },
  })

/**
 * Metric rows of a run: the REST backlog plus live `run.metrics:<id>` pushes, merged by epoch so the overlap between
 * the two never duplicates a point.
 */
export function useRunMetrics(runId: string | null): MetricRow[] {
  const [state, setState] = useState<{ id: string | null; rows: MetricRow[] }>({ id: null, rows: [] })
  useEffect(() => {
    if (!runId) return
    let live = true
    const add = (rows: MetricRow[]) => live && setState((s) => ({ id: runId, rows: mergeMetrics(s.id === runId ? s.rows : [], rows) }))
    const off = socket.subscribeTopic(`run.metrics:${runId}`, (d) => d && typeof d === 'object' && add([d as MetricRow]))
    void api.GET('/api/runs/{run_id}/metrics', { params: { path: { run_id: runId } } }).then(({ data }) => data && add(data.metrics as MetricRow[]))
    return () => {
      live = false
      off()
    }
  }, [runId])
  return state.id === runId ? state.rows : []
}

/** Live `detail` of a job (`job:<id>`); null while none arrived or the job is not active. */
export function useJobDetail(job: JobInfo | null): TrainDetail | null {
  const id = job && isActive(job) ? job.id : null
  const [state, setState] = useState<{ id: string | null; d: TrainDetail | null }>({ id: null, d: null })
  useEffect(() => {
    if (!id) return
    return socket.subscribeTopic(`job:${id}`, (v) => {
      const d = parseDetail(v)
      if (d) setState({ id, d })
    })
  }, [id])
  return id && state.id === id ? state.d : null
}

// ---- ONNX tester ----

export const testerModelsQuery = {
  queryKey: ['tester', 'models'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/tester/models')
    if (error || !data) throw new Error('failed to load models')
    return data.models
  },
  staleTime: 5_000,
}
export const useTesterModels = () => useQuery(testerModelsQuery)

export interface SamplePageData {
  rev: string
  total: number
  ids: { id: number; label: string }[]
}

export const useSamples = (dataset: string | null, cls: string, page: number, pageSize: number) =>
  useQuery({
    queryKey: ['tester', 'samples', dataset, cls, page, pageSize] as const,
    enabled: !!dataset,
    staleTime: 10_000,
    placeholderData: (prev) => prev,
    queryFn: async (): Promise<SamplePageData> => {
      const { data, error } = await api.GET('/api/datasets/{name}/samples', {
        params: { path: { name: dataset! }, query: { offset: page * pageSize, limit: pageSize, ...(cls ? { class: cls } : {}) } },
      })
      if (error || !data) throw new Error('failed to load samples')
      return { rev: data.rev, total: data.total, ids: data.samples.map((r) => ({ id: r.id, label: r.label })) }
    },
  })

/** A uniformly random sample id of a dataset (optionally within one class). */
export async function randomSampleId(dataset: string, cls: string, total: number): Promise<number | null> {
  if (total <= 0) return null
  const offset = Math.floor(Math.random() * total)
  const { data } = await api.GET('/api/datasets/{name}/samples', { params: { path: { name: dataset }, query: { offset, limit: 1, ...(cls ? { class: cls } : {}) } } })
  return data?.samples[0]?.id ?? null
}

export async function startEvaluate(model: string, dataset: string, confThresh: number): Promise<JobInfo | null> {
  const { data, error } = await api.POST('/api/tester/evaluate', { body: { model, dataset, conf_thresh: confThresh } })
  if (!data) {
    toast.error(detailOf(error) || 'Could not start evaluation')
    return null
  }
  void queryClient.invalidateQueries({ queryKey: ['tester', 'eval-runs'] })
  return data
}

const evalRunsKey = ['tester', 'eval-runs'] as const

export function useEvalModelRuns(polling: boolean) {
  useRefetchWhenDone(evalRunsKey, polling)
  return useQuery({
    queryKey: evalRunsKey,
    refetchInterval: polling ? 2000 : false,
    queryFn: async () => {
      const { data, error } = await api.GET('/api/runs', { params: { query: { kind: 'eval-model' } } })
      if (error || !data) throw new Error('failed to load evaluation runs')
      return data
    },
  })
}

/** Blob/data URL helpers for uploads: read a File as a data URL. */
export const readAsDataUrl = (f: File): Promise<string> =>
  new Promise((res, rej) => {
    const r = new FileReader()
    r.onload = () => res(String(r.result))
    r.onerror = () => rej(r.error)
    r.readAsDataURL(f)
  })

export { detailOf }
