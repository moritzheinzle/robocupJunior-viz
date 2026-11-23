import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const applyDoc = vi.fn(async () => ({ issues: [], rev: 2 }))
vi.mock('./api', () => ({ applyDoc: (...a: unknown[]) => (applyDoc as (...x: unknown[]) => unknown)(...a) }))
vi.mock('../../ds', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('../../api/queryClient', () => ({ queryClient: {} }))
vi.mock('../../ws/socket', () => ({ socket: {} }))

import { bindAutoApply } from './gridActions'
import { blankDoc } from './edit'
import { useMaze } from './store'

describe('auto-apply', () => {
  let off: () => void
  beforeEach(() => {
    vi.useFakeTimers()
    applyDoc.mockClear()
    useMaze.getState().load(blankDoc(3, 3, 'A'))
    useMaze.setState({ autoApply: false })
    off = bindAutoApply(1500)
  })
  afterEach(() => {
    off()
    vi.useRealTimers()
  })
  const edit = (name: string) => {
    useMaze.getState().dispatch({ type: 'rename', name })
    const doc = useMaze.getState().hist!.present
    useMaze.getState().setIssues(doc, [])
  }

  it('does nothing while off', () => {
    edit('B')
    vi.advanceTimersByTime(5000)
    expect(applyDoc).not.toHaveBeenCalled()
  })

  it('applies once, 1.5 s after the last edit', () => {
    useMaze.setState({ autoApply: true })
    edit('B')
    vi.advanceTimersByTime(1000)
    edit('C')
    vi.advanceTimersByTime(1400)
    expect(applyDoc).not.toHaveBeenCalled()
    vi.advanceTimersByTime(200)
    expect(applyDoc).toHaveBeenCalledTimes(1)
  })

  it('never applies a document with rule errors, or while an apply is pending', () => {
    useMaze.setState({ autoApply: true })
    useMaze.getState().dispatch({ type: 'rename', name: 'X' })
    const doc = useMaze.getState().hist!.present
    useMaze.getState().setIssues(doc, [{ severity: 'error', code: 'x', message: 'm', level: 0, col: 0, row: 0, side: null } as never])
    vi.advanceTimersByTime(5000)
    expect(applyDoc).not.toHaveBeenCalled()
    useMaze.getState().setIssues(doc, [])
    useMaze.getState().markApplying(doc)
    vi.advanceTimersByTime(5000)
    expect(applyDoc).not.toHaveBeenCalled()
  })
})
