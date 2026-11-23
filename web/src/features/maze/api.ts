import { useQuery } from '@tanstack/react-query'
import { api } from '../../api/client'
import type { components } from '../../api/schema'
import type { GeneratorParams, IssueDto, MazeDoc, MazeInfo } from './types'

type JobResult = components['schemas']['MazeJobResult']

const errText = (e: unknown): string => {
  const d = (e as { detail?: unknown } | undefined)?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d)) return d.map((x: { msg?: string }) => x.msg ?? '').join('; ')
  return 'request failed'
}

/** The server always sends complete documents (the generated type marks defaulted fields optional). */
export const asDoc = (d: unknown): MazeDoc => d as MazeDoc

export const mazesQuery = {
  queryKey: ['mazes'] as const,
  queryFn: async (): Promise<{ mazes: MazeInfo[]; current: string | null }> => {
    const { data, error } = await api.GET('/api/mazes')
    if (error || !data) throw new Error(errText(error))
    return { mazes: data.mazes, current: data.current ?? null }
  },
  staleTime: 5_000,
}
export const useMazeList = (enabled = true) => useQuery({ ...mazesQuery, enabled })

/** The maze that is live in the arena. */
export async function fetchLiveMaze(): Promise<{ doc: MazeDoc; rev: number; path: string | null }> {
  const { data, error } = await api.GET('/api/maze')
  if (error || !data) throw new Error(errText(error))
  return { doc: asDoc(data.doc), rev: data.maze_rev, path: data.path ?? null }
}

export async function validateDoc(doc: MazeDoc, signal?: AbortSignal): Promise<IssueDto[]> {
  const { data, error } = await api.POST('/api/maze/validate', { body: { doc }, signal })
  if (error || !data) throw new Error(errText(error))
  return data.issues
}

/** Poll a maze job until it ends (the jobs tray shows it meanwhile) and return its result. */
export async function waitMazeJob(id: string, timeoutMs = 120_000): Promise<JobResult> {
  const t0 = Date.now()
  for (;;) {
    const { data, error } = await api.GET('/api/maze/jobs/{job_id}', { params: { path: { job_id: id } } })
    if (error || !data) throw new Error(errText(error))
    const st = data.job.state
    if (st === 'succeeded') return data
    if (st === 'failed' || st === 'cancelled') throw new Error(data.job.error ?? `job ${st}`)
    if (Date.now() - t0 > timeoutMs) throw new Error('timed out')
    await new Promise((r) => setTimeout(r, 120))
  }
}

export async function loadMazeFile(path: string): Promise<void> {
  const { data, error } = await api.POST('/api/maze/load', { body: { path } })
  if (error || !data) throw new Error(errText(error))
  await waitMazeJob(data.id)
}

/** Apply the document to the 3D scene (non-blocking rebuild job). */
export async function applyDoc(doc: MazeDoc): Promise<{ rev: number | null; issues: IssueDto[] }> {
  const { data, error } = await api.PUT('/api/maze', { body: { doc, rebuild: true } })
  if (error || !data) throw new Error(errText(error))
  if (!data.job) return { rev: null, issues: data.issues ?? [] }
  const res = await waitMazeJob(data.job.id)
  return { rev: res.maze_rev ?? null, issues: data.issues ?? [] }
}

export async function saveDoc(doc: MazeDoc, path: string, format: '2027' | 'v1'): Promise<{ path: string; issues: IssueDto[] }> {
  const { data, error } = await api.POST('/api/maze/export', { body: { path, format, doc } })
  if (error || !data) throw new Error(errText(error))
  return { path: data.path, issues: data.issues ?? [] }
}

export async function generateMaze(config: GeneratorParams, load: boolean): Promise<{ doc: MazeDoc; issues: IssueDto[]; rev: number | null }> {
  const { data, error } = await api.POST('/api/maze/generate', { body: { config, load } })
  if (error || !data) throw new Error(errText(error))
  const res = await waitMazeJob(data.id)
  if (!res.doc) throw new Error('generator returned no document')
  return { doc: asDoc(res.doc), issues: res.issues ?? [], rev: res.maze_rev ?? null }
}

/** Default generator parameters straight from the OpenAPI schema (so the form never drifts from the server). */
export function slug(name: string): string {
  return name.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'maze'
}
