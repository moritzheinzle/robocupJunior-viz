import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../../api/client'
import type { components } from '../../api/schema'
import { ApiError } from './api'
import type { Cam, DebugInfo, FrameDetail, FrameList } from './debugModel'

type JobInfo = components['schemas']['JobInfo']

const fail = (status: number, body: unknown, fallback: string): never => {
  throw new ApiError(status, body, fallback)
}

/** Which combos of a run can be replayed (`available: false` for runs recorded before debug data existed). */
export function useDebugInfo(runId: string) {
  return useQuery({
    queryKey: ['runs', runId, 'debug'] as const,
    retry: false,
    queryFn: async (): Promise<DebugInfo> => {
      const { data, error, response } = await api.GET('/api/runs/{run_id}/debug', { params: { path: { run_id: runId } } })
      return data ?? fail(response.status, error, 'Could not load the debug data')
    },
  })
}

export function useDebugFrames(runId: string, combo: string, diagnosisJob: string | null) {
  return useQuery({
    queryKey: ['runs', runId, 'debug', combo, 'frames', diagnosisJob] as const,
    enabled: !!combo,
    retry: false,
    queryFn: async (): Promise<FrameList> => {
      const { data, error, response } = await api.GET('/api/runs/{run_id}/debug/{combo}/frames', { params: { path: { run_id: runId, combo } } })
      return data ?? fail(response.status, error, 'Could not load the frames')
    },
  })
}

/** One re-rendered frame. A busy scene (409) is retried every 2 s so the view recovers by itself. */
export function useDebugFrame(runId: string, combo: string, frame: number, cam: Cam, enabled: boolean) {
  return useQuery({
    queryKey: ['runs', runId, 'debug', combo, 'frame', frame, cam] as const,
    enabled: enabled && !!combo,
    placeholderData: (prev) => prev,
    staleTime: 60_000,
    retry: (n, e) => e instanceof ApiError && e.status === 409 && n < 30,
    retryDelay: 2000,
    queryFn: async (): Promise<FrameDetail> => {
      const { data, error, response } = await api.GET('/api/runs/{run_id}/debug/{combo}/frames/{frame}', {
        params: { path: { run_id: runId, combo, frame }, query: { cam } },
      })
      return data ?? fail(response.status, error, 'Could not render the frame')
    },
  })
}

/** Poll one job (the diagnosis) while it is queued or running. */
export function useJobPoll(jobId: string | null) {
  return useQuery({
    queryKey: ['jobs', 'poll', jobId] as const,
    enabled: !!jobId,
    retry: false,
    refetchInterval: (q) => (q.state.data && !['queued', 'running'].includes(q.state.data.state) ? false : 600),
    queryFn: async (): Promise<JobInfo> => {
      const { data, error, response } = await api.GET('/api/jobs/{job_id}', { params: { path: { job_id: jobId as string } } })
      return data ?? fail(response.status, error, 'Could not read the job')
    },
  })
}

export function useDiagnose(runId: string, combo: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (): Promise<JobInfo> => {
      const { data, error, response } = await api.POST('/api/runs/{run_id}/debug/{combo}/diagnosis', { params: { path: { run_id: runId, combo } } })
      return data ?? fail(response.status, error, 'Could not start the diagnosis')
    },
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['runs', runId, 'debug'] }),
  })
}

export async function cancelJob(jobId: string): Promise<void> {
  await api.POST('/api/jobs/{job_id}/cancel', { params: { path: { job_id: jobId } } })
}
