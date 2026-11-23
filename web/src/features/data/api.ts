import { useQuery } from '@tanstack/react-query'
import { toast } from '../../ds'
import { api } from '../../api/client'
import { queryClient } from '../../api/queryClient'
import { refreshSettings, settingsQuery } from '../../api/queries/settings'
import type { JobInfo } from '../jobs/jobs'
import { applyGenPreset, type AppSettings, type CaptureResponse, type GenPresetApplied } from './model'

/** `detail` of a FastAPI error body (string, or the first validation message). */
function detailOf(error: unknown): string {
  const d = (error as { detail?: unknown } | undefined)?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d) && d.length) return String((d[0] as { msg?: unknown }).msg ?? '')
  return ''
}

export const victimsQuery = {
  queryKey: ['data', 'victims'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/data/studio/victims')
    if (error || !data) throw new Error('failed to load victims')
    return data
  },
  staleTime: 5_000,
}
export const useStudioVictims = () => useQuery(victimsQuery)

export const victimPresetsQuery = {
  queryKey: ['data', 'presets', 'victim'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/data/presets/victim')
    if (error || !data) throw new Error('failed to load presets')
    return data.names
  },
  staleTime: 30_000,
}
export const useVictimPresets = () => useQuery(victimPresetsQuery)

export const genPresetsQuery = {
  queryKey: ['data', 'presets', 'generate'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/data/presets/generate')
    if (error || !data) throw new Error('failed to load presets')
    return data.presets
  },
  staleTime: 30_000,
}
export const useGenPresets = () => useQuery(genPresetsQuery)

export const roiScriptsQuery = {
  queryKey: ['data', 'roi-scripts'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/data/roi-scripts')
    if (error || !data) throw new Error('failed to load ROI scripts')
    return data
  },
  staleTime: 0, // "active" follows the Vision tab the user switches to
}
export const useRoiScripts = () => useQuery(roiScriptsQuery)

export const datasetsQuery = {
  queryKey: ['datasets'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/datasets')
    if (error || !data) throw new Error('failed to load datasets')
    return data
  },
  staleTime: 10_000,
}
export const useDatasets = () => useQuery(datasetsQuery)

/** Render one victim view (the frame arrives on the `data.victim` stream). */
export async function captureVictim(seed?: number): Promise<CaptureResponse | null> {
  const { data, error, response } = await api.POST('/api/data/studio/capture', { params: { query: seed == null ? {} : { seed } } })
  if (!data) {
    toast.error(detailOf(error) || (response.status === 409 ? 'No victims in this category' : 'Capture failed'))
    return null
  }
  return data
}

export async function saveVictimPreset(name: string): Promise<boolean> {
  const { data, error } = await api.POST('/api/data/presets/victim', { body: { name } })
  if (!data) {
    toast.error(detailOf(error) || 'Could not save preset')
    return false
  }
  queryClient.setQueryData(victimPresetsQuery.queryKey, data.names)
  toast.success(`Saved preset "${name}"`)
  return true
}

export async function applyVictimPreset(name: string): Promise<void> {
  const { data, error } = await api.POST('/api/data/presets/victim/{name}/apply', { params: { path: { name } } })
  if (!data) return void toast.error(detailOf(error) || 'Could not apply preset')
  const cur = queryClient.getQueryData<AppSettings>(settingsQuery.queryKey)
  if (cur) queryClient.setQueryData(settingsQuery.queryKey, { ...cur, data: { ...cur.data, studio: data } })
  else void refreshSettings()
}

export async function deleteVictimPreset(name: string): Promise<void> {
  const { data, error } = await api.DELETE('/api/data/presets/victim/{name}', { params: { path: { name } } })
  if (!data) return void toast.error(detailOf(error) || 'Could not delete preset')
  queryClient.setQueryData(victimPresetsQuery.queryKey, data.names)
}

export async function saveGenPreset(name: string): Promise<boolean> {
  const { data, error } = await api.POST('/api/data/presets/generate', { body: { name } })
  if (!data) {
    toast.error(detailOf(error) || 'Could not save preset')
    return false
  }
  queryClient.setQueryData(genPresetsQuery.queryKey, data.presets)
  toast.success(`Saved preset "${name}"`)
  return true
}

export async function applyGenPresetByName(name: string): Promise<void> {
  const { data, error } = await api.POST('/api/data/presets/generate/{name}/apply', { params: { path: { name } } })
  if (!data) return void toast.error(detailOf(error) || 'Could not apply preset')
  const cur = queryClient.getQueryData<AppSettings>(settingsQuery.queryKey)
  if (cur) queryClient.setQueryData(settingsQuery.queryKey, applyGenPreset(cur, data as GenPresetApplied))
  else void refreshSettings()
}

export async function deleteGenPreset(name: string): Promise<void> {
  const { data, error } = await api.DELETE('/api/data/presets/generate/{name}', { params: { path: { name } } })
  if (!data) return void toast.error(detailOf(error) || 'Could not delete preset')
  queryClient.setQueryData(genPresetsQuery.queryKey, data.presets)
}

/** Start a dataset generation job with the persisted `data.generate` settings. */
export async function startGeneration(): Promise<JobInfo | null> {
  const { data, error } = await api.POST('/api/data/generate')
  if (!data) {
    toast.error(detailOf(error) || 'Could not start generation')
    return null
  }
  return data
}
