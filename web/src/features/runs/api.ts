import { useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { api } from '../../api/client'
import { socket } from '../../ws/socket'
import { mergeRows, type MetricRow } from './metrics'
import { formatApiError, pageQuery, type CompareResult, type RunDetail, type RunFilters, type RunPage } from './model'

/** A failed API call with the HTTP status, so screens can tell 404 (gone) from the rest. */
export class ApiError extends Error {
  status: number
  constructor(status: number, body: unknown, fallback: string) {
    super(formatApiError(body, fallback))
    this.status = status
  }
}

/** Cursor-paged runs (newest first). Every `runs.changed` event refetches the loaded pages. */
export function useRunsPage(filters: RunFilters) {
  return useInfiniteQuery({
    queryKey: ['runs', 'page', filters] as const,
    initialPageParam: null as string | null,
    getNextPageParam: (last: RunPage) => last.next_cursor,
    placeholderData: (prev) => prev,
    queryFn: async ({ pageParam }): Promise<RunPage> => {
      const { data, error, response } = await api.GET('/api/runs/page', { params: { query: pageQuery(filters, pageParam) } })
      if (!data) throw new ApiError(response.status, error, 'Could not load runs')
      return data
    },
  })
}

export function useRunDetail(id: string) {
  return useQuery({
    queryKey: ['runs', 'detail', id] as const,
    retry: (n, e) => !(e instanceof ApiError && e.status === 404) && n < 2,
    queryFn: async (): Promise<RunDetail> => {
      const { data, error, response } = await api.GET('/api/runs/{run_id}', { params: { path: { run_id: id } } })
      if (!data) throw new ApiError(response.status, error, 'Could not load run')
      return data
    },
  })
}

/**
 * All metric rows of a run: the REST backlog, plus `run.metrics:<id>` pushes while it runs. Pushes are buffered and
 * folded in at most four times a second so a fast job cannot starve the UI thread.
 */
export function useRunMetricRows(id: string, running: boolean): { rows: MetricRow[]; loading: boolean } {
  const qc = useQueryClient()
  const backlog = useQuery({
    queryKey: ['runs', 'metrics', id] as const,
    staleTime: running ? 0 : 60_000,
    queryFn: async (): Promise<MetricRow[]> => {
      const { data, error, response } = await api.GET('/api/runs/{run_id}/metrics', { params: { path: { run_id: id } } })
      if (!data) throw new ApiError(response.status, error, 'Could not load metrics')
      return data.metrics as MetricRow[]
    },
  })
  const [live, setLive] = useState<{ id: string; rows: MetricRow[] }>({ id, rows: [] })
  const pending = useRef<MetricRow[]>([])
  useEffect(() => {
    if (!running) return
    let timer: ReturnType<typeof setTimeout> | null = null
    const flush = () => {
      timer = null
      const batch = pending.current
      pending.current = []
      if (batch.length) setLive((s) => ({ id, rows: mergeRows(s.id === id ? s.rows : [], batch) }))
    }
    const off = socket.subscribeTopic(`run.metrics:${id}`, (d) => {
      if (!d || typeof d !== 'object') return
      pending.current.push(d as MetricRow)
      timer ??= setTimeout(flush, 250)
    })
    return () => {
      off()
      if (timer) clearTimeout(timer)
      pending.current = []
    }
  }, [id, running])
  // when a run stops, reconcile once with the file (the last rows may have raced the topic)
  const was = useRef(running)
  useEffect(() => {
    if (was.current && !running) void qc.invalidateQueries({ queryKey: ['runs', 'metrics', id] })
    was.current = running
  }, [running, id, qc])
  const rows = mergeRows(backlog.data ?? [], live.id === id ? live.rows : [])
  return { rows, loading: backlog.isPending }
}

export function useCompare(ids: string[], event: string, x: string) {
  return useQuery({
    queryKey: ['runs', 'compare', ids, event, x] as const,
    enabled: ids.length >= 2,
    retry: false,
    placeholderData: (prev) => prev,
    queryFn: async (): Promise<CompareResult> => {
      const { data, error, response } = await api.POST('/api/runs/compare', { body: { ids, event: event || null, x: x || null, max_points: 500 } })
      if (!data) throw new ApiError(response.status, error, 'Could not compare runs')
      return data
    },
  })
}

export async function patchRun(id: string, patch: { name?: string; tags?: string[]; notes?: string }): Promise<{ ok: boolean; status: number; message: string }> {
  const { error, response } = await api.PATCH('/api/runs/{run_id}', { params: { path: { run_id: id } }, body: patch })
  return { ok: response.ok, status: response.status, message: response.ok ? '' : formatApiError(error, 'Could not save') }
}

export async function deleteRun(id: string, force: boolean): Promise<{ status: number; body: unknown }> {
  const { error, response } = await api.DELETE('/api/runs/{run_id}', { params: { path: { run_id: id }, query: force ? { force: true } : {} } })
  return { status: response.status, body: error }
}
