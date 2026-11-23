import { useQuery } from '@tanstack/react-query'
import { api } from '../client'
import { queryClient } from '../queryClient'

export const metaQuery = {
  queryKey: ['meta'] as const,
  queryFn: async () => {
    const { data, error } = await api.GET('/api/meta')
    if (error || !data) throw new Error('failed to load /api/meta')
    return data
  },
  staleTime: Infinity,
}

export const useMeta = () => useQuery(metaQuery)

/** Synchronous read for command `when` predicates; false until /api/meta has loaded. */
export const isDevServer = (): boolean => queryClient.getQueryData<{ dev?: boolean }>(metaQuery.queryKey)?.dev === true
