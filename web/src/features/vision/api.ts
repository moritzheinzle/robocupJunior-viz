import { useQuery } from '@tanstack/react-query'
import { toast } from '../../ds'
import { api } from '../../api/client'
import { queryClient } from '../../api/queryClient'
import { socket } from '../../ws/socket'
import { createEditor, type EditorIO, type Result } from './editor'
import { errorList, type TabDetail } from './model'

type Res = { data?: unknown; error?: unknown; response: Response }

/** Fold an openapi-fetch result into `Result`; a network failure becomes status 0. */
export async function run<T>(call: () => Promise<Res>): Promise<Result<T>> {
  try {
    const { data, error, response } = await call()
    if (data !== undefined && response.ok) return { ok: true, status: response.status, errors: [], data: data as T }
    const errors = errorList(error)
    return { ok: false, status: response.status, errors: errors.length ? errors : [`request failed (${response.status})`], data: undefined as T }
  } catch (e) {
    return { ok: false, status: 0, errors: [e instanceof Error ? e.message : 'network error'], data: undefined as T }
  }
}

const path = (tab: string) => ({ params: { path: { tab_id: tab } } })

export const restIO: EditorIO = {
  putGraph: (tab, graph, baseRev) =>
    run<TabDetail>(() => api.PUT('/api/vision/tabs/{tab_id}/graph', { ...path(tab), body: { graph, base_rev: baseRev } })),
  getTab: (tab) => run<TabDetail>(() => api.GET('/api/vision/tabs/{tab_id}', path(tab))),
  patchParam: (tab, node, key, value) =>
    run(() => api.PATCH('/api/vision/tabs/{tab_id}/nodes/{node_id}/params', { params: { path: { tab_id: tab, node_id: node } }, body: { key, value } })),
  patchTab: (tab, body) => run<TabDetail>(() => api.PATCH('/api/vision/tabs/{tab_id}', { ...path(tab), body: { clear_inspect: false, ...body } })),
  wsPatch: (tab, node, key, value) => void socket.send({ t: 'patch', target: 'vision.node', tab, node, key, value }),
  notify: (kind, text) => (kind === 'error' ? toast.error(text) : toast(text)),
}

/** The one editing session of the app (a single Vision tab is open at a time). */
export const useEditor = createEditor(restIO)

// -- queries -----------------------------------------------------------------------------------------------------

export const catalogQuery = {
  queryKey: ['vision', 'nodes'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/vision/nodes')
    if (error || !data) throw new Error('failed to load the node catalog')
    return data.nodes
  },
  staleTime: Infinity,
}
export const useCatalog = () => useQuery(catalogQuery)

export const sourcesQuery = {
  queryKey: ['vision', 'sources'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/vision/sources')
    if (error || !data) throw new Error('failed to load sources')
    return data.sources
  },
  staleTime: 1_000,
  // availability changes without any request of ours (robot connects, frames stop, the Live API gets frames)
  refetchInterval: 2_000,
}
export const useSources = () => useQuery(sourcesQuery)

export const presetsQuery = {
  queryKey: ['vision', 'presets'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/vision/presets')
    if (error || !data) throw new Error('failed to load presets')
    return data.presets
  },
  staleTime: 5_000,
}
export const usePresets = () => useQuery(presetsQuery)

export const tabsQuery = {
  queryKey: ['vision', 'tabs'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/vision/tabs')
    if (error || !data) throw new Error('failed to load tabs')
    return data
  },
  staleTime: 2_000,
}
export const useTabs = () => useQuery(tabsQuery)
export const refreshTabs = () => queryClient.invalidateQueries({ queryKey: tabsQuery.queryKey })

// -- tab and preset actions --------------------------------------------------------------------------------------

export function fetchTab(id: string): Promise<Result<TabDetail>> {
  return restIO.getTab(id)
}

export async function createTab(body: { name?: string; clone_from?: string; builtin_preset?: number } = {}): Promise<TabDetail | null> {
  const r = await run<TabDetail>(() => api.POST('/api/vision/tabs', { body }))
  void refreshTabs()
  if (!r.ok) {
    toast.error(r.errors[0])
    return null
  }
  return r.data
}

/** Closes a tab on the server (a tab with unsaved work is autosaved there). The last tab cannot be closed. */
export async function deleteTab(id: string): Promise<boolean> {
  const r = await run(() => api.DELETE('/api/vision/tabs/{tab_id}', path(id)))
  void refreshTabs()
  if (!r.ok) toast.error(r.errors[0])
  return r.ok
}

export async function activateTab(id: string): Promise<void> {
  await run(() => api.PATCH('/api/vision/tabs/{tab_id}', { ...path(id), body: { active: true, clear_inspect: false } }))
}

/** Replace the tab's graph with a preset. The caller adopts the returned detail into the editor. */
export async function loadPreset(tab: string, which: { builtin: number } | { file: string }): Promise<TabDetail | null> {
  const r = await run<TabDetail>(() => api.POST('/api/vision/tabs/{tab_id}/preset/load', { ...path(tab), body: which }))
  if (!r.ok) {
    toast.error(r.errors[0])
    return null
  }
  void refreshTabs()
  return r.data
}

/** Write the tab's graph to `assets/vision_pipelines/<name>.json`. Overwrites; confirm in the UI before calling. */
export async function savePreset(tab: string, name: string): Promise<string | null> {
  const r = await run<{ name: string; path: string }>(() => api.POST('/api/vision/tabs/{tab_id}/preset/save', { ...path(tab), body: { name } }))
  void queryClient.invalidateQueries({ queryKey: presetsQuery.queryKey })
  if (!r.ok) {
    toast.error(r.errors[0])
    return null
  }
  return r.data.path
}

/** Download the tab's graph as C++. Pending edits are committed first so the file matches the screen. */
export async function exportCpp(tab: string): Promise<void> {
  await useEditor.getState().flush()
  let res: Response
  try {
    res = await fetch(`/api/vision/tabs/${encodeURIComponent(tab)}/cpp`, { method: 'POST' })
  } catch {
    toast.error('C++ export failed: no connection')
    return
  }
  if (!res.ok) {
    toast.error(`C++ export failed (${res.status})`)
    return
  }
  const name = /filename="([^"]+)"/.exec(res.headers.get('Content-Disposition') ?? '')?.[1] ?? 'pipeline.cpp'
  const url = URL.createObjectURL(await res.blob())
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}
