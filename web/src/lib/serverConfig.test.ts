// @vitest-environment jsdom
import { describe, expect, it, beforeEach } from 'vitest'
import { getApiBaseUrl, getStoredBackendUrl, getWsUrl, normalizeBackendUrl, setStoredBackendUrl } from './serverConfig'

describe('serverConfig', () => {
  beforeEach(() => {
    localStorage.clear()
  })

  it('normalizes valid URLs and rejects invalid ones', () => {
    expect(normalizeBackendUrl('http://10.0.0.5:8000/')).toBe('http://10.0.0.5:8000')
    expect(normalizeBackendUrl('https://sim.example.com/foo/bar')).toBe('https://sim.example.com')
    expect(normalizeBackendUrl('not a url')).toBe('')
    expect(normalizeBackendUrl('')).toBe('')
  })

  it('persists backend URL and derives API/WS URLs', () => {
    expect(getStoredBackendUrl()).toBe('')
    setStoredBackendUrl('https://gpu-box:8443/')
    expect(getStoredBackendUrl()).toBe('https://gpu-box:8443')
    expect(getApiBaseUrl()).toBe('https://gpu-box:8443')
    expect(getWsUrl()).toBe('wss://gpu-box:8443/ws')

    setStoredBackendUrl('')
    expect(getStoredBackendUrl()).toBe('')
  })
})
