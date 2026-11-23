import { useMemo } from 'react'
import type { components } from '../../api/client'
import { defineTopic, useTopic } from '../../ws/topics'

export type JobInfo = components['schemas']['JobInfo']
type JobsMsg = { type: 'snapshot'; jobs: JobInfo[] } | { type: 'job.updated'; job: JobInfo }
type JobsState = Record<string, JobInfo>

// The `jobs` topic: one snapshot on subscribe (also after every reconnect), then job.updated deltas.
defineTopic<JobsMsg, JobsState>('jobs', (prev, msg) => {
  if (msg.type === 'snapshot') return Object.fromEntries(msg.jobs.map((j) => [j.id, j]))
  return { ...prev, [msg.job.id]: msg.job }
})

export const isActive = (j: JobInfo): boolean => j.state === 'queued' || j.state === 'running'

/** All jobs, active first, then newest first. Subscribes to the `jobs` topic while mounted. */
export function useJobs(): JobInfo[] {
  const byId = useTopic<JobsState>('jobs')
  return useMemo(
    () =>
      Object.values(byId ?? {}).sort(
        (a, b) => Number(isActive(b)) - Number(isActive(a)) || b.created_at - a.created_at,
      ),
    [byId],
  )
}
