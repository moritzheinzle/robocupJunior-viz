// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { EVAL_DEFAULTS, LEGACY_KEY, legacyEvalPatch, migrateLegacyEval, type EvalConfig } from './evalStore'

const server = (o: Partial<EvalConfig> = {}): EvalConfig => ({ ...EVAL_DEFAULTS, ...o })

describe('legacyEvalPatch', () => {
  it('migrates valid values that the server still has at their default', () => {
    expect(legacyEvalPatch({ selected: ['a', 'b'], maxSimS: 30, speed: 0.2, camHz: 20 }, server())).toEqual({
      selected: ['a', 'b'],
      maxSimS: 30,
      speed: 0.2,
      camHz: 20,
    })
  })
  it('never overwrites a value the server has saved', () => {
    const p = legacyEvalPatch({ selected: ['a'], maxSimS: 30, speed: 0.2, camHz: 20 }, server({ selected: ['x'], maxSimS: 60, speed: 0.4 }))
    expect(p).toEqual({ camHz: 20 })
  })
  it('drops invalid and out-of-range values', () => {
    expect(legacyEvalPatch({ selected: [1], maxSimS: 99999, speed: 'fast', camHz: 0 }, server())).toEqual({})
    expect(legacyEvalPatch({ selected: [''] }, server())).toEqual({})
    expect(legacyEvalPatch(null, server())).toEqual({})
    expect(legacyEvalPatch('x', server())).toEqual({})
  })
})

describe('migrateLegacyEval', () => {
  beforeEach(() => localStorage.clear())

  it('applies the patch once and removes the old key', async () => {
    localStorage.setItem(LEGACY_KEY, JSON.stringify({ open: true, maxSimS: 45 }))
    const apply = vi.fn().mockResolvedValue(undefined)
    expect(await migrateLegacyEval(server(), apply)).toBe(true)
    expect(apply).toHaveBeenCalledWith({ maxSimS: 45 })
    expect(localStorage.getItem(LEGACY_KEY)).toBeNull()
    expect(localStorage.getItem('rcj.arena.evalOpen')).toBe('1')
    expect(await migrateLegacyEval(server(), apply)).toBe(false) // second load: nothing left
    expect(apply).toHaveBeenCalledTimes(1)
  })

  it('keeps the key when the server rejects the patch, so the next load retries', async () => {
    localStorage.setItem(LEGACY_KEY, JSON.stringify({ maxSimS: 45 }))
    const apply = vi.fn().mockRejectedValue(new Error('422'))
    expect(await migrateLegacyEval(server(), apply)).toBe(false)
    expect(localStorage.getItem(LEGACY_KEY)).not.toBeNull()
  })

  it('drops a corrupt value without patching', async () => {
    localStorage.setItem(LEGACY_KEY, '{nope')
    const apply = vi.fn()
    expect(await migrateLegacyEval(server(), apply)).toBe(true)
    expect(apply).not.toHaveBeenCalled()
    expect(localStorage.getItem(LEGACY_KEY)).toBeNull()
  })
})
