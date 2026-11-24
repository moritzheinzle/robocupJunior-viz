import { describe, expect, it } from 'vitest'
import { FRONTEND_VERSION, isVersionMismatch } from './version'

describe('version', () => {
  it('exposes a valid semver frontend version from package.json', () => {
    expect(FRONTEND_VERSION).toMatch(/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/)
    expect(FRONTEND_VERSION).not.toBe('0.0.0')
  })

  it('detects server/frontend version mismatches', () => {
    expect(isVersionMismatch(undefined)).toBe(false)
    expect(isVersionMismatch(FRONTEND_VERSION)).toBe(false)
    expect(isVersionMismatch('99.99.99')).toBe(true)
  })
})
