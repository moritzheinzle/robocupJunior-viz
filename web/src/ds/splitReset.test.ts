// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'
import { resetSplitSizes } from './components/SplitPane'

describe('resetSplitSizes', () => {
  beforeEach(() => localStorage.clear())

  it('removes only the persisted pane sizes', () => {
    localStorage.setItem('rcj.split.arena.eval', '300')
    localStorage.setItem('rcj.split.arena.split', '500')
    localStorage.setItem('rcj.theme', 'dark')
    expect(resetSplitSizes()).toBe(2)
    expect(localStorage.getItem('rcj.split.arena.eval')).toBeNull()
    expect(localStorage.getItem('rcj.theme')).toBe('dark')
  })
})
