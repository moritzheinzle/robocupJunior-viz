import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'
import { api } from '../../api/client'
import type { RunItem } from '../runs/model'
import { pipelineStates, type StepState } from './model'

/** The newest runs, enough to cover the lineage of the latest run of every step. */
const WINDOW = 500

/**
 * Pipeline step states. The query key starts with `runs`, so the existing `runs.changed` WS invalidation
 * refreshes it live; there is no polling. Empty until runs have loaded, so loading or an API error never reads as "no runs yet".
 */
export function usePipeline(): StepState[] {
  const q = useQuery({
    queryKey: ['runs', 'pipeline'] as const,
    placeholderData: (prev) => prev,
    queryFn: async (): Promise<RunItem[]> => {
      const { data } = await api.GET('/api/runs/page', { params: { query: { limit: WINDOW } } })
      if (!data) throw new Error('Could not load runs')
      return data.items
    },
  })
  return useMemo(() => (q.data ? pipelineStates(q.data) : []), [q.data])
}
