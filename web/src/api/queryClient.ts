import { QueryClient } from '@tanstack/react-query'

/** Singleton so non-React code (commands, the events listener) can read and invalidate the cache. */
export const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 30_000, retry: 1, refetchOnWindowFocus: false } },
})
