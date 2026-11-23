import { useQuery } from '@tanstack/react-query'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type components } from '../../api/client'
import { queryClient } from '../../api/queryClient'
import { settingsQuery, type AppSettings } from '../../api/queries/settings'
import { socket } from '../../ws/socket'
import { defineTopic, useTopic } from '../../ws/topics'
import type { JobInfo } from '../jobs/jobs'
import { errText, type CalibSetStatus, type Endpoint, type PowerAction, type RobotStatus, type StreamerResult } from './model'

/** The project builds without `strict`, so this is one shape (a union would not narrow): on failure `data` is undefined. */
export interface Result<T> {
  ok: boolean
  status: number
  message: string
  data: T
}

type Res = { data?: unknown; error?: unknown; response: Response }

/** Fold an openapi-fetch result into `Result`; a network failure becomes status 0. */
async function run<T>(call: () => Promise<Res>, fallback: string): Promise<Result<T>> {
  try {
    const { data, error, response } = await call()
    if (data !== undefined && response.ok) return { ok: true, status: response.status, message: '', data: data as T }
    return { ok: false, status: response.status, message: errText(error, `${fallback} (${response.status})`), data: undefined as T }
  } catch (e) {
    return { ok: false, status: 0, message: e instanceof Error ? e.message : 'network error', data: undefined as T }
  }
}

// -- status -------------------------------------------------------------------------------------------------------

defineTopic<RobotStatus>('robot.telemetry', (_prev, msg) => msg)

export const statusQuery = {
  queryKey: ['robot', 'status'] as const,
  queryFn: async (): Promise<RobotStatus> => {
    const { data, error } = await api.GET('/api/robot/status')
    if (error || !data) throw new Error('failed to load the robot status')
    return data
  },
  staleTime: Infinity,
}

const setStatus = (s: RobotStatus) => queryClient.setQueryData(statusQuery.queryKey, s)

export interface LiveStatus {
  status: RobotStatus | undefined
  /** Best estimate of the server clock now, in epoch ms. Ticks once a second. */
  serverNowMs: number
}

const arrivals = new WeakMap<object, number>()

/**
 * The robot status: the `robot.telemetry` topic (pushed while anything changes) merged with the REST status, whichever is newer.
 * The server clock estimate keeps advancing on its own, so an endpoint whose pushes stop turns stale without a new message.
 */
export function useRobotStatus(): LiveStatus {
  const topic = useTopic<RobotStatus>('robot.telemetry')
  const rest = useQuery(statusQuery).data
  const [, tick] = useState(0)
  useEffect(() => {
    const t = setInterval(() => tick((n) => n + 1), 1000)
    return () => clearInterval(t)
  }, [])
  const status = useMemo(() => (topic && (!rest || topic.server_time_ms >= rest.server_time_ms) ? topic : (rest ?? topic)), [topic, rest])
  if (status && !arrivals.has(status)) arrivals.set(status, performance.now())
  const arrived = status ? (arrivals.get(status) ?? performance.now()) : 0
  return { status, serverNowMs: status ? status.server_time_ms + (performance.now() - arrived) : Date.now() }
}

// -- connection ---------------------------------------------------------------------------------------------------

export type ConnectionPatch = Partial<components['schemas']['RobotConnection']>

/** Save `robot.connection`. The server validates; a 422 comes back as a readable message. Nothing is connected by this. */
export async function patchConnection(patch: ConnectionPatch): Promise<Result<AppSettings>> {
  const r = await run<AppSettings>(() => api.PATCH('/api/settings', { body: { robot: { connection: patch } } }), 'Could not save the connection')
  if (r.ok) queryClient.setQueryData(settingsQuery.queryKey, r.data)
  return r
}

/** Save any other `robot.*` settings (streamer options, calibration camera and board). */
export async function patchRobotSettings(patch: Record<string, unknown>): Promise<Result<AppSettings>> {
  const r = await run<AppSettings>(() => api.PATCH('/api/settings', { body: { robot: patch } }), 'Could not save the setting')
  if (r.ok) queryClient.setQueryData(settingsQuery.queryKey, r.data)
  void queryClient.invalidateQueries({ queryKey: ['robot', 'calib', 'status'] })
  return r
}

export async function connectLink(endpoint: Endpoint): Promise<Result<RobotStatus>> {
  const r = await run<RobotStatus>(() => api.POST('/api/robot/link/connect', { body: { endpoint } }), 'Could not connect')
  if (r.ok) setStatus(r.data)
  return r
}

export async function disconnectLink(endpoint: Endpoint): Promise<Result<RobotStatus>> {
  const r = await run<RobotStatus>(() => api.POST('/api/robot/link/disconnect', { body: { endpoint } }), 'Could not disconnect')
  if (r.ok) setStatus(r.data)
  return r
}

// -- streamer -----------------------------------------------------------------------------------------------------

export type StreamerAction = 'start' | 'stop' | 'refresh'

export function streamerAction(action: StreamerAction): Promise<Result<StreamerResult>> {
  const paths = { start: '/api/robot/streamer/start', stop: '/api/robot/streamer/stop', refresh: '/api/robot/streamer/refresh' } as const
  return run<StreamerResult>(() => api.POST(paths[action]), `Streamer ${action} failed`)
}

export function setStreamerMode(mode: 'json' | 'image' | 'both'): Promise<Result<StreamerResult>> {
  return run<StreamerResult>(() => api.POST('/api/robot/streamer/mode', { body: { mode } }), 'Could not set the mode')
}

// -- deploy -------------------------------------------------------------------------------------------------------

export function startDeploy(body: components['schemas']['DeployRequest']): Promise<Result<JobInfo>> {
  return run<JobInfo>(() => api.POST('/api/robot/deploy', { body }), 'Deploy was refused')
}

export function cancelJob(id: string): Promise<Result<unknown>> {
  return run(() => api.POST('/api/jobs/{job_id}/cancel', { params: { path: { job_id: id } } }), 'Cancel failed')
}

export type RunLite = components['schemas']['RunListItem']

/** Runs of one kind, newest first. The key starts with `runs`, so `runs.changed` refreshes it; `poll` adds a fast refetch while a job runs. */
export function useRunsOfKind(kind: 'deploy' | 'calib', poll: boolean) {
  return useQuery({
    queryKey: ['runs', 'robot', kind] as const,
    refetchInterval: poll ? 1000 : false,
    placeholderData: (prev) => prev,
    queryFn: async (): Promise<RunLite[]> => {
      const { data, error } = await api.GET('/api/runs', { params: { query: { kind } } })
      if (error || !data) throw new Error(`failed to load ${kind} runs`)
      return data
    },
  })
}

export interface LogLine {
  seq: number
  t: number
  level: string
  line: string
}

/** Live log of a job: the backlog arrives with `reset`, then lines are appended (deduplicated by `seq`). */
export function useJobLog(jobId: string | null): LogLine[] {
  const [state, setState] = useState<{ id: string | null; lines: LogLine[] }>({ id: null, lines: [] })
  useEffect(() => {
    if (!jobId) return
    return socket.subscribeTopic(`job.log:${jobId}`, (d) => {
      const m = d as { id?: string; lines?: LogLine[]; reset?: boolean } | null
      if (!m || !Array.isArray(m.lines)) return
      setState((s) => {
        const base = s.id === jobId && !m.reset ? s.lines : []
        const seen = new Set(base.map((l) => l.seq))
        const add = m.lines!.filter((l) => !seen.has(l.seq))
        return { id: jobId, lines: [...base, ...add].slice(-500) }
      })
    })
  }, [jobId])
  return state.id === jobId ? state.lines : []
}

// -- calibration --------------------------------------------------------------------------------------------------

export const calibStatusKey = ['robot', 'calib', 'status'] as const

export function useCalibStatus() {
  return useQuery({
    queryKey: calibStatusKey,
    refetchInterval: 3000,
    placeholderData: (prev) => prev,
    queryFn: async (): Promise<CalibSetStatus> => {
      const { data, error } = await api.GET('/api/robot/calib/status')
      if (error || !data) throw new Error('failed to load the calibration set')
      return data
    },
  })
}

export const refreshCalibStatus = () => queryClient.invalidateQueries({ queryKey: calibStatusKey })

export async function captureFrame(force: boolean): Promise<Result<components['schemas']['CalibCaptureResult']>> {
  const r = await run<components['schemas']['CalibCaptureResult']>(() => api.POST('/api/robot/calib/capture', { body: { force } }), 'Capture failed')
  void refreshCalibStatus()
  return r
}

export async function clearSet(): Promise<Result<components['schemas']['CalibClearResult']>> {
  const r = await run<components['schemas']['CalibClearResult']>(() => api.POST('/api/robot/calib/clear'), 'Clear failed')
  void refreshCalibStatus()
  return r
}

export function useCalibFolders() {
  return useQuery({
    queryKey: ['robot', 'calib-folders'],
    queryFn: async () => {
      const { data, error } = await api.GET('/api/robot/calib/folders')
      if (error || !data) throw new Error('failed to list the image folders')
      return data
    },
  })
}

/** Calibrate the captured set, or (with `folder`) an allowed image folder; the board and model come from the robot settings. */
export async function runCalibration(folder?: string): Promise<Result<JobInfo>> {
  const r = await run<JobInfo>(() => (folder ? api.POST('/api/robot/calib/run', { body: { folder } }) : api.POST('/api/robot/calib/run')), 'Calibration was refused')
  void refreshCalibStatus()
  return r
}

export function applyCalibration(runId: string): Promise<Result<components['schemas']['CalibApplyResult']>> {
  return run<components['schemas']['CalibApplyResult']>(() => api.POST('/api/robot/calib/apply', { body: { run_id: runId } }), 'Apply failed')
}

/** `calibration.json` of a run (read for the before/after preview). */
export function useCalibArtifact(runId: string | null) {
  return useQuery({
    queryKey: ['runs', 'robot', 'artifact', runId] as const,
    enabled: !!runId,
    staleTime: 60_000,
    queryFn: async (): Promise<unknown> => {
      const res = await fetch(`/api/runs/${runId}/artifacts/calibration.json`)
      if (!res.ok) throw new Error('no calibration.json')
      return res.json()
    },
  })
}

// -- power --------------------------------------------------------------------------------------------------------

/** Ask for a single-use confirmation token (nothing is sent to the robot). The token is returned to the caller and kept nowhere else. */
export function requestPowerToken(action: PowerAction): Promise<Result<components['schemas']['PowerResponse']>> {
  return run<components['schemas']['PowerResponse']>(() => api.POST('/api/robot/power', { body: { action } }), 'Could not request a confirmation')
}

export function confirmPower(action: PowerAction, token: string): Promise<Result<components['schemas']['PowerResponse']>> {
  return run<components['schemas']['PowerResponse']>(() => api.POST('/api/robot/power', { body: { action, confirm: token } }), 'The robot did not accept the action')
}

/** Keeps `useRef` imports honest for hooks that need a stable mutable value. */
export const useLatest = <T,>(v: T) => {
  const r = useRef(v)
  r.current = v
  return r
}
