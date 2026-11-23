const STORAGE_KEY = 'rcj.backendUrl'

function readStorage(): string {
  try {
    return typeof localStorage === 'undefined' ? '' : (localStorage.getItem(STORAGE_KEY) ?? '')
  } catch {
    return ''
  }
}

/** Normalize a backend origin URL (strip trailing slashes). Empty means same origin. */
export function normalizeBackendUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '')
  if (!trimmed) return ''
  try {
    const u = new URL(trimmed)
    return u.origin
  } catch {
    return ''
  }
}

export function getStoredBackendUrl(): string {
  return normalizeBackendUrl(readStorage())
}

export function setStoredBackendUrl(raw: string): string {
  const normalized = normalizeBackendUrl(raw)
  try {
    if (typeof localStorage !== 'undefined') {
      if (normalized) localStorage.setItem(STORAGE_KEY, normalized)
      else localStorage.removeItem(STORAGE_KEY)
    }
  } catch {
    // ignore storage quota / privacy mode errors
  }
  return normalized
}

/** Base HTTP origin for REST calls (`/api/*`). */
export function getApiBaseUrl(): string {
  const custom = getStoredBackendUrl()
  if (custom) return custom
  return typeof location === 'undefined' ? '' : location.origin
}

/** WebSocket endpoint (`/ws`) derived from the configured backend URL or current host. */
export function getWsUrl(): string {
  const custom = getStoredBackendUrl()
  if (custom) {
    const u = new URL(custom)
    const proto = u.protocol === 'https:' ? 'wss' : 'ws'
    return `${proto}://${u.host}/ws`
  }
  if (typeof location === 'undefined') return 'ws://127.0.0.1:8000/ws'
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${location.host}/ws`
}
