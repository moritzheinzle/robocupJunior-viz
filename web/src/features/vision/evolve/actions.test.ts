import { describe, expect, it, vi } from 'vitest'
import type { Result } from '../editor'
import type { TabDetail } from '../model'
import { replaceTab, type ReplaceIO } from './actions'

const ok = <T>(data: T): Result<T> => ({ ok: true, status: 200, errors: [], data })
const fail = <T>(status: number, ...errors: string[]): Result<T> => ({ ok: false, status, errors, data: undefined as T })
const tab = (id: string, rev: number): TabDetail => ({ id, name: id, rev }) as unknown as TabDetail

function setup(over: Partial<ReplaceIO> = {}, state: { tab: string | null; rev: number; settled: boolean } = { tab: 't1', rev: 7, settled: true }) {
  const calls: string[] = []
  const io: ReplaceIO = {
    editorTabId: () => state.tab,
    editorRev: () => state.rev,
    editorSettled: () => state.settled,
    flush: vi.fn(async () => {
      calls.push('flush')
      state.rev = 9 // committing pending edits moves the revision
    }),
    fetchRev: vi.fn(async () => {
      calls.push('fetchRev')
      return ok(4)
    }),
    replace: vi.fn(async (t: string, rev: number) => {
      calls.push(`replace:${t}@${rev}`)
      return ok(tab(t, rev + 1))
    }),
    adopt: vi.fn(() => void calls.push('adopt')),
    refreshTabs: vi.fn(() => void calls.push('refresh')),
    ...over,
  }
  return { io, calls, state }
}

describe('replaceTab', () => {
  it('flushes the editor first and uses its current revision for the open tab, then adopts the result', async () => {
    const { io, calls } = setup()
    const r = await replaceTab(io, 't1')
    expect(calls).toEqual(['flush', 'replace:t1@9', 'adopt', 'refresh'])
    expect(r.ok).toBe(true)
    expect(r.adopted).toBe(true)
    expect(io.fetchRev).not.toHaveBeenCalled()
  })

  it('asks the server for the revision of a tab that is not open and leaves the editor alone', async () => {
    const { io, calls } = setup({}, { tab: 't1', rev: 7, settled: true })
    const r = await replaceTab(io, 't2')
    expect(calls).toEqual(['fetchRev', 'replace:t2@4', 'refresh'])
    expect(io.flush).not.toHaveBeenCalled()
    expect(io.adopt).not.toHaveBeenCalled()
    expect(r.adopted).toBe(false)
  })

  it('does not overwrite an edit the user made while the request ran', async () => {
    const state = { tab: 't1', rev: 7, settled: true }
    const { io } = setup(
      {
        replace: vi.fn(async (t: string, rev: number) => {
          state.settled = false // an edit landed meanwhile
          return ok(tab(t, rev + 1))
        }),
      },
      state,
    )
    const r = await replaceTab(io, 't1')
    expect(r.ok).toBe(true)
    expect(r.adopted).toBe(false)
    expect(io.adopt).not.toHaveBeenCalled()
  })

  it('explains a 409 as a changed tab and adopts nothing', async () => {
    const { io } = setup({ replace: vi.fn(async () => fail<TabDetail>(409, 'revision moved')) })
    const r = await replaceTab(io, 't1')
    expect(r.ok).toBe(false)
    expect(r.problem?.kind).toBe('stale')
    expect(r.problem?.text).toMatch(/changed/)
    expect(io.adopt).not.toHaveBeenCalled()
    expect(io.refreshTabs).not.toHaveBeenCalled()
  })

  it('reports a vanished target tab without trying to replace it', async () => {
    const { io } = setup({ fetchRev: vi.fn(async () => fail<number>(404, 'no tab')) })
    const r = await replaceTab(io, 't9')
    expect(r.problem?.kind).toBe('gone')
    expect(io.replace).not.toHaveBeenCalled()
  })

  it('reports a rejected graph as a plain problem', async () => {
    const { io } = setup({ replace: vi.fn(async () => fail<TabDetail>(422, 'cycle')) })
    const r = await replaceTab(io, 't1')
    expect(r.problem).toEqual({ kind: 'other', text: 'cycle' })
  })
})
