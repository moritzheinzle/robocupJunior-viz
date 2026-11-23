import { QueryClientProvider } from '@tanstack/react-query'
import { useEffect, type ReactNode } from 'react'
import { metaQuery } from '../api/queries/meta'
import { queryClient } from '../api/queryClient'
import { Toaster } from '../ds'
import { installHotkeys } from '../lib/hotkeys'
import { socket } from '../ws/socket'
import { registerAppCommands } from './appCommands'

/** Server `events` topic -> cache invalidation (settings and runs live in TanStack Query). */
function EventsBridge() {
  useEffect(
    () =>
      socket.subscribeTopic('events', (data) => {
        const kind = (data as { kind?: string } | null)?.kind
        if (kind === 'settings.changed') void queryClient.invalidateQueries({ queryKey: ['settings'] })
        else if (kind === 'datasets.changed') void queryClient.invalidateQueries({ queryKey: ['datasets'] })
        else if (kind === 'runs.changed') void queryClient.invalidateQueries({ queryKey: ['runs'] })
      }),
    [],
  )
  return null
}

export function Providers({ children }: { children: ReactNode }) {
  useEffect(() => {
    socket.connect()
    void queryClient.prefetchQuery(metaQuery)
    const offKeys = installHotkeys()
    const offCommands = registerAppCommands()
    return () => {
      offKeys()
      offCommands()
    }
  }, [])
  return (
    <QueryClientProvider client={queryClient}>
      {children}
      <EventsBridge />
      <Toaster />
    </QueryClientProvider>
  )
}
