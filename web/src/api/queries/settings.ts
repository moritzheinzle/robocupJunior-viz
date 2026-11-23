import { useQuery } from '@tanstack/react-query'
import { api } from '../client'
import type { components } from '../client'
import { queryClient } from '../queryClient'
import { socket } from '../../ws/socket'

export type AppSettings = components['schemas']['AppSettings']

export const settingsQuery = {
  queryKey: ['settings'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/settings')
    if (error || !data) throw new Error('failed to load /api/settings')
    return data
  },
  staleTime: Infinity,
}

export const useSettings = () => useQuery(settingsQuery)

export function getPath(obj: unknown, path: string): unknown {
  let cur: unknown = obj
  for (const seg of path.split('.')) {
    if (cur == null || typeof cur !== 'object') return undefined
    cur = (cur as Record<string, unknown>)[seg]
  }
  return cur
}

function setIn(obj: unknown, parts: string[], value: unknown): unknown {
  if (!parts.length) return value
  const [head, ...rest] = parts
  if (Array.isArray(obj)) {
    const copy = [...obj]
    copy[Number(head)] = setIn(copy[Number(head)], rest, value)
    return copy
  }
  const o = (obj ?? {}) as Record<string, unknown>
  return { ...o, [head]: setIn(o[head], rest, value) }
}

/**
 * The server merge-patches objects but replaces arrays, so a path through an array index (`...lights.1.size`) is
 * sent as the whole array with that element changed. Returns the wire path and value.
 */
export function wirePatch(settings: unknown, path: string, value: unknown): { path: string; value: unknown } {
  const parts = path.split('.')
  const i = parts.findIndex((p) => /^\d+$/.test(p))
  if (i < 0) return { path, value }
  const arrPath = parts.slice(0, i).join('.')
  return { path: arrPath, value: setIn(getPath(settings, arrPath), parts.slice(i), value) }
}

function nest(path: string, value: unknown): Record<string, unknown> {
  return path.split('.').reduceRight<unknown>((acc, p) => ({ [p]: acc }), value) as Record<string, unknown>
}

const current = (): AppSettings | undefined => queryClient.getQueryData<AppSettings>(settingsQuery.queryKey)

/** Live drag: coalesced WS patch, applied to the running sim by the server (not persisted until `patchSettings`). */
export function patchLive(path: string, value: unknown): void {
  const w = wirePatch(current(), path, value)
  socket.send({ t: 'patch', path: w.path, value: w.value })
}

/** Commit: persisted REST merge-patch; the query cache takes the server's response. */
export async function patchSettings(path: string, value: unknown): Promise<void> {
  const w = wirePatch(current(), path, value)
  const { data } = await api.PATCH('/api/settings', { body: nest(w.path, w.value) })
  if (data) queryClient.setQueryData(settingsQuery.queryKey, data)
}

export function refreshSettings(): Promise<void> {
  return queryClient.invalidateQueries({ queryKey: settingsQuery.queryKey })
}
