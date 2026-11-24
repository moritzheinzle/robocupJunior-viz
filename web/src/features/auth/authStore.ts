import { create } from 'zustand'
import { api } from '../../api/client'
import { queryClient } from '../../api/queryClient'

export type AuthState = 'unknown' | 'open' | 'locked' | 'authenticated'

interface AuthStore {
  status: AuthState
  busy: boolean
  error: string | null
  checkAuth: () => Promise<void>
  login: (token: string) => Promise<boolean>
  logout: () => Promise<void>
  markLocked: () => void
}

function detailFromError(err: unknown, fallback: string): string {
  if (err && typeof err === 'object' && 'detail' in err && typeof (err as { detail: unknown }).detail === 'string') {
    return (err as { detail: string }).detail
  }
  return fallback
}

export const useAuth = create<AuthStore>((set) => ({
  status: 'unknown',
  busy: false,
  error: null,
  checkAuth: async () => {
    try {
      const { data } = await api.GET('/api/auth/status')
      if (!data) {
        set({ status: 'open', error: null })
        return
      }
      if (!data.required) set({ status: 'open', error: null })
      else if (data.authenticated) set({ status: 'authenticated', error: null })
      else set({ status: 'locked', error: null })
    } catch {
      set({ status: 'open', error: null })
    }
  },
  login: async (token: string) => {
    set({ busy: true, error: null })
    try {
      const { data, error, response } = await api.POST('/api/auth/login', { body: { token } })
      if (data?.authenticated) {
        set({ status: 'authenticated', busy: false, error: null })
        await queryClient.invalidateQueries()
        return true
      }
      const fallback = response.status === 429 ? 'Too many failed attempts. Please wait.' : 'Invalid access token'
      set({ busy: false, error: detailFromError(error, fallback) })
      return false
    } catch {
      set({ busy: false, error: 'Could not reach the server' })
      return false
    }
  },
  logout: async () => {
    try {
      const { data } = await api.POST('/api/auth/logout')
      queryClient.clear()
      set({ status: data && !data.required ? 'open' : 'locked', error: null })
    } catch {
      set({ status: 'locked', error: null })
    }
  },
  markLocked: () => set((s) => (s.status === 'authenticated' ? { status: 'locked', error: null } : s)),
}))
