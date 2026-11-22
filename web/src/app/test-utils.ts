import type { JobInfo } from '../features/jobs/jobs'
import { useTopicStore } from '../ws/topics'

/** Test helper: put jobs into the `jobs` topic state as if the server had sent them. */
export function useJobsFixture(jobs: Partial<JobInfo>[]): void {
  const byId = Object.fromEntries(
    jobs.map((j, i) => [
      j.id,
      { kind: 'demo', executor: 'process', resources: [], progress: null, progress_text: '', created_at: 100 - i, ...j },
    ]),
  )
  useTopicStore.setState({ data: { jobs: byId } })
}
