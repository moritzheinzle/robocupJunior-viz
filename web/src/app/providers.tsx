import { QueryClientProvider } from '@tanstack/react-query'
import { useEffect, type ReactNode } from 'react'
import { api } from '../api/client'
import { metaQuery } from '../api/queries/meta'
import { queryClient } from '../api/queryClient'
import { Toaster } from '../ds'
import { useAuth } from '../features/auth/authStore'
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
  const authStatus = useAuth((a) => a.status)
  const checkAuth = useAuth((a) => a.checkAuth)
  const markLocked = useAuth((a) => a.markLocked)

  useEffect(() => {
    const mw = {
      onResponse({ request, response }: { request: Request; response: Response }) {
        if (response.status === 401 && !new URL(request.url, location.origin).pathname.startsWith('/api/auth/')) {
          markLocked()
        }
        return response
      },
    }
    api.use(mw)
    void checkAuth()
    const offKeys = installHotkeys()
    const offCommands = registerAppCommands()
    return () => {
      api.eject(mw)
      offKeys()
      offCommands()
    }
  }, [checkAuth, markLocked])

  useEffect(() => {
    if (authStatus === 'open' || authStatus === 'authenticated') {
      socket.connect()
      void queryClient.prefetchQuery(metaQuery)
    }
  }, [authStatus])
  return (
    <QueryClientProvider client={queryClient}>
      {children}
      <EventsBridge />
      <Toaster />
    </QueryClientProvider>
  )
}
