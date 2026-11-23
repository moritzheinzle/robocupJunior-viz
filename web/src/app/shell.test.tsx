// @vitest-environment jsdom
import { act, cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClientProvider } from '@tanstack/react-query'
import { Router } from 'wouter'
import { queryClient } from '../api/queryClient'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useJobsFixture } from './test-utils'
import { registerAppCommands } from './appCommands'
import { Palette } from './Palette'
import { JobsTray } from '../features/jobs/JobsTray'
import { installHotkeys, setSectionScope } from '../lib/hotkeys'
import { listCommands, registerCommand } from '../lib/commands'
import { useUi } from './uiStore'

let off: (() => void)[] = []

beforeEach(() => {
  history.replaceState(null, '', '/arena')
  useUi.setState({ paletteOpen: false, helpOpen: false, jobsOpen: false })
  off = [installHotkeys(), registerAppCommands()]
})
afterEach(() => {
  off.forEach((o) => o())
  setSectionScope(null)
  cleanup()
  vi.unstubAllGlobals()
})

describe('hotkeys', () => {
  it('1-7 navigate, but not while typing in an input', async () => {
    const user = userEvent.setup()
    render(<input aria-label="name" />)
    await user.keyboard('3')
    expect(location.pathname).toBe('/data')
    await user.keyboard('6')
    expect(location.pathname).toBe('/runs')

    await user.click(screen.getByLabelText('name'))
    await user.keyboard('2')
    expect(location.pathname).toBe('/runs')
    expect((screen.getByLabelText('name') as HTMLInputElement).value).toBe('2')
  })

  it('Mod+K opens the palette even inside an input', async () => {
    const user = userEvent.setup()
    render(
      <>
        <input aria-label="name" />
        <Palette />
      </>,
    )
    await user.click(screen.getByLabelText('name'))
    await user.keyboard('{Control>}k{/Control}')
    expect(useUi.getState().paletteOpen).toBe(true)
  })

  it('section-scoped hotkeys only fire inside their section; scopes resolve to the highest', async () => {
    const user = userEvent.setup()
    const run = vi.fn()
    const dispose = registerCommand({ id: 't.r', title: 'Reset', group: 'Arena', hotkey: 'r', hotkeyScope: 'section:arena', run })
    await user.keyboard('r')
    expect(run).not.toHaveBeenCalled()
    act(() => setSectionScope('arena'))
    await user.keyboard('r')
    expect(run).toHaveBeenCalledTimes(1)
    dispose()
  })
})

describe('command palette', () => {
  it('lists registered commands grouped, with hotkeys, and runs the selected one', async () => {
    const user = userEvent.setup()
    const run = vi.fn()
    const dispose = registerCommand({ id: 't.gen', title: 'Generate maze', group: 'Maze', run })
    render(<Palette />)
    act(() => useUi.getState().setPaletteOpen(true))
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText('Generate maze')).toBeTruthy()
    expect(within(dialog).getByText('Go to Vision')).toBeTruthy()
    expect(within(dialog).getByText('Navigation')).toBeTruthy()
    expect(within(dialog).getAllByText('K').length).toBeGreaterThan(0) // the Mod+K hint
    expect(listCommands().map((c) => c.id)).toContain('nav.vision')
    expect(within(dialog).queryByText('Start demo job')).toBeNull() // not a dev server

    await user.click(within(dialog).getByText('Generate maze'))
    expect(run).toHaveBeenCalled()
    expect(useUi.getState().paletteOpen).toBe(false)
    dispose()
  })
})

describe('JobsTray', () => {
  it('renders jobs from the jobs topic and cancels a running one', async () => {
    const fetchMock = vi.fn(async (_req: Request) => new Response('{}', { headers: { 'content-type': 'application/json' } }))
    vi.stubGlobal('fetch', fetchMock)
    useJobsFixture([
      { id: 'j1', title: 'Train CNN', state: 'running', progress: 0.42, progress_text: 'epoch 3/10' },
      { id: 'j2', title: 'Old eval', state: 'succeeded', run_id: 'r9' },
    ])
    const user = userEvent.setup()
    render(
      <QueryClientProvider client={queryClient}>
        <Router>
          <JobsTray />
        </Router>
      </QueryClientProvider>,
    )
    expect(screen.getByText('1 running')).toBeTruthy()
    await user.click(screen.getByTestId('jobs-trigger'))
    const rows = await screen.findAllByTestId('job-row')
    expect(rows).toHaveLength(2)
    expect(within(rows[0]).getByText('Train CNN')).toBeTruthy()
    expect(within(rows[0]).getByText('running')).toBeTruthy()
    expect(within(rows[0]).getByRole('progressbar').getAttribute('aria-valuenow')).toBe('42')
    expect(within(rows[1]).getByText('succeeded')).toBeTruthy()
    expect(within(rows[1]).getByRole('link', { name: 'Open run' }).getAttribute('href')).toBe('/runs/r9')

    await user.click(within(rows[0]).getByRole('button', { name: 'Cancel job' }))
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalled())
    const req = fetchMock.mock.calls[0][0]
    expect(req.method).toBe('POST')
    expect(new URL(req.url).pathname).toBe('/api/jobs/j1/cancel')
  })
})
