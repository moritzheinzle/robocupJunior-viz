import { useEffect, useMemo } from 'react'
import { create } from 'zustand'
import { toast } from '../../../ds'
import { socket, useConnection } from '../../../ws/socket'
import { isActive, useJobs, type JobInfo } from '../../jobs/jobs'
import { buildBenchmark, control, getDetail, hardCancel, listSessions, pickSession, refreshBenchmarks, startEvolve } from './api'
import { configProblem, isTerminal, type Intent } from './model'
import { ingest, useEvolve } from './store'

/** Fetch the job's state over REST (first paint, reconnect, and after every control answer). */
export async function refresh(id: string): Promise<void> {
  const r = await getDetail(id)
  if (r.ok) ingest(r.data)
  else if (r.status === 404 && useEvolve.getState().jobId === id) useEvolve.getState().markLost()
}

export function followJob(id: string | null): void {
  useEvolve.getState().follow(id)
  if (id) void refresh(id)
}

/** After a reload: attach to the running evolution (else the newest one the server still keeps). Returns the job id. */
export async function attachRunning(): Promise<string | null> {
  const r = await listSessions()
  if (!r.ok) return null
  const s = pickSession(r.data.sessions)
  if (s) followJob(s.job_id)
  return s?.job_id ?? null
}

// -- benchmark builds --------------------------------------------------------------------------------------------

interface BuildState {
  /** The build the setup panel follows. */
  jobId: string | null
  benchmarkId: string | null
  error: string | null
  set(b: Partial<Pick<BuildState, 'jobId' | 'benchmarkId' | 'error'>>): void
}
export const useBuild = create<BuildState>((set) => ({ jobId: null, benchmarkId: null, error: null, set: (b) => set(b) }))

/** Build (or reuse) the benchmark described by the form and follow its job. */
export async function runBuild(): Promise<void> {
  const { benchmark } = useEvolve.getState()
  useBuild.getState().set({ error: null })
  const r = await buildBenchmark(benchmark)
  if (!r.ok) {
    useBuild.getState().set({ error: r.errors[0] })
    return
  }
  const b = r.data
  if (b.cached || !b.job) {
    useEvolve.getState().setBenchmarkId(b.benchmark_id)
    void refreshBenchmarks()
    toast('That benchmark is already cached')
    return
  }
  useBuild.getState().set({ jobId: b.job.id, benchmarkId: b.benchmark_id })
}

// -- starting ----------------------------------------------------------------------------------------------------

export interface StartOutcome {
  ok: boolean
  kind: 'busy' | 'rebuild' | 'invalid' | 'other' | 'started'
  text: string
}

/** Start an evolution with the form's settings. 409 = another one runs, 404 = the pack was evicted from the cache. */
export async function runStart(name: string | null): Promise<StartOutcome> {
  const { config, benchmarkId, seedTab } = useEvolve.getState()
  const problem = configProblem(config)
  if (problem) return { ok: false, kind: 'invalid', text: problem }
  if (!benchmarkId) return { ok: false, kind: 'invalid', text: 'Build or pick a benchmark first' }
  const r = await startEvolve(config, benchmarkId, seedTab, name)
  if (r.ok) {
    followJob(r.data.id)
    return { ok: true, kind: 'started', text: '' }
  }
  if (r.status === 409) return { ok: false, kind: 'busy', text: r.errors[0] ?? 'An evolution is already running' }
  if (r.status === 404) {
    void refreshBenchmarks()
    return { ok: false, kind: 'rebuild', text: 'The benchmark is no longer cached (it was evicted). Rebuild it, then start again.' }
  }
  return { ok: false, kind: r.status === 422 ? 'invalid' : 'other', text: r.errors[0] ?? `start failed (${r.status})` }
}

// -- controls ----------------------------------------------------------------------------------------------------

/** Pause or resume. The server reaches `paused` only once in-flight candidates finish, so remember the request. */
export async function togglePause(): Promise<void> {
  const { jobId, detail, intent } = useEvolve.getState()
  if (!jobId || !detail || isTerminal(detail.state)) return
  const pausing = detail.state === 'paused' ? false : intent === 'pause' ? false : true
  const next: Intent = pausing ? 'pause' : 'resume'
  useEvolve.getState().setIntent(next)
  const r = await control(jobId, pausing ? 'pause' : 'resume')
  if (r.ok) ingest(r.data)
  else {
    useEvolve.getState().setIntent(null)
    toast.error(r.status === 409 ? 'The evolution already ended' : (r.errors[0] ?? 'Could not change the pause state'))
    void refresh(jobId)
  }
}

export async function stopRun(): Promise<void> {
  const { jobId } = useEvolve.getState()
  if (!jobId) return
  const r = await control(jobId, 'stop')
  if (r.ok) ingest(r.data)
  else if (r.status !== 409) toast.error(r.errors[0] ?? 'Could not stop')
}

export async function burst(): Promise<void> {
  const { jobId } = useEvolve.getState()
  if (!jobId) return
  const r = await control(jobId, 'burst')
  if (r.ok) toast('Mutation burst: x2.5 for 3 generations')
  else toast.error(r.status === 409 ? (r.errors[0] ?? 'Not possible right now') : (r.errors[0] ?? 'Burst failed'))
}

export async function cancelRun(): Promise<void> {
  const { jobId } = useEvolve.getState()
  if (!jobId) return
  const r = await hardCancel(jobId)
  if (!r.ok) toast.error(r.errors[0] ?? 'Could not cancel')
}

// -- the mounted follower ----------------------------------------------------------------------------------------

/** How often a requested pause or resume is checked while the server has not reached it yet. */
const PENDING_POLL_MS = 400

const isBuild = (j: JobInfo) => j.kind === 'evolve.benchmark'

/**
 * Keeps the store in step with the server while Vision is mounted (also while the node graph is shown, so switching
 * views loses nothing): reattaches after a reload, subscribes to the followed job, refetches after a reconnect and
 * watches the benchmark build. It renders nothing and reads no live detail, so it never re-renders the Vision screen.
 */
export function EvolveFollower(): null {
  const jobId = useEvolve((s) => s.jobId)
  const conn = useConnection((c) => c.state)
  const jobs = useJobs()
  const build = useBuild((b) => b.jobId)
  const pending = useEvolve((e) => e.intent !== null)

  useEffect(() => {
    if (!useEvolve.getState().jobId) void attachRunning()
  }, [])

  useEffect(() => {
    if (!jobId) return
    return socket.subscribeTopic(`job:${jobId}`, ingest)
  }, [jobId])

  useEffect(() => {
    if (jobId && conn === 'open') void refresh(jobId)
  }, [jobId, conn])

  // The server does not push the moment it reaches `paused` (the publish is rate limited and nothing follows while paused),
  // so a requested pause or resume is polled until it has happened.
  useEffect(() => {
    if (!jobId || !pending) return
    const t = setInterval(() => void refresh(jobId), PENDING_POLL_MS)
    return () => clearInterval(t)
  }, [jobId, pending])

  const buildJob = useMemo(() => jobs.find((j) => j.id === build) ?? null, [jobs, build])
  useEffect(() => {
    if (!buildJob || isActive(buildJob)) return
    const { benchmarkId } = useBuild.getState()
    useBuild.getState().set({ jobId: null, benchmarkId: null })
    void refreshBenchmarks()
    if (buildJob.state === 'succeeded' && benchmarkId) {
      useEvolve.getState().setBenchmarkId(benchmarkId)
      toast('Benchmark ready')
    } else if (buildJob.state === 'failed') useBuild.getState().set({ error: buildJob.error ?? 'Benchmark build failed' })
  }, [buildJob])

  return null
}

export { isBuild }
