// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { QueryClientProvider } from '@tanstack/react-query'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { queryClient } from '../api/queryClient'
import { ArenaCommands } from '../features/arena/Arena'
import { MazeCommands } from '../features/maze/commands'
import { listCommands } from '../lib/commands'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('palette commands registered by the shell', () => {
  it('Arena and Maze actions are available outside their sections (ImGui palette parity)', () => {
    history.replaceState(null, '', '/data/studio')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')))
    render(
      <QueryClientProvider client={queryClient}>
        <ArenaCommands />
        <MazeCommands />
      </QueryClientProvider>,
    )
    const ids = new Set(listCommands().map((c) => c.id))
    for (const id of [
      'arena.auto', 'arena.reset', 'arena.cams', 'arena.follow', 'arena.view.3d', 'arena.view.2d', 'arena.view.split', 'arena.center',
      'arena.blink', 'arena.blink.toggle', 'arena.rays', 'arena.slam3d', 'arena.clearMap', 'arena.lens.reset', 'arena.replay.toggle',
      'arena.tab.drive', 'arena.tab.lens', 'eval.toggle', 'eval.run', 'eval.stop', 'eval.replay',
      'maze.generate', 'maze.open', 'maze.new',
    ]) expect(ids, id).toContain(id)
  })

  it('a view command switches to the Arena first', () => {
    history.replaceState(null, '', '/data/studio')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')))
    render(
      <QueryClientProvider client={queryClient}>
        <ArenaCommands />
      </QueryClientProvider>,
    )
    listCommands().find((c) => c.id === 'arena.view.2d')!.run()
    expect(location.pathname).toBe('/arena')
  })
})
