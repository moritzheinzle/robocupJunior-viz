// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { queryClient } from '../../api/queryClient'
import { settingsQuery, wirePatch } from '../../api/queries/settings'
import { socket } from '../../ws/socket'
import { SettingField } from './SettingField'

const settings = {
  arena: { drive: { manual_speed: 0.18 }, lighting: { lights: [{ size: 1 }, { size: 2 }] } },
}

beforeEach(() => {
  queryClient.setQueryData(settingsQuery.queryKey, settings)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const mount = (path: string) =>
  render(
    <QueryClientProvider client={queryClient}>
      <SettingField path={path} label="Manual" />
    </QueryClientProvider>,
  )

describe('SettingField', () => {
  it('takes range and unit from the schema', () => {
    mount('arena.drive.manual_speed')
    const thumb = screen.getByRole('slider')
    expect(thumb.getAttribute('aria-valuemin')).toBe('0.05')
    expect(thumb.getAttribute('aria-valuemax')).toBe('0.4')
    expect(screen.getByText('m/s')).toBeTruthy()
  })

  it('streams a WS patch while dragging and persists on commit', async () => {
    const send = vi.spyOn(socket, 'send').mockReturnValue(true)
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ arena: { drive: { manual_speed: 0.19 } } }), { headers: { 'content-type': 'application/json' } }))
    vi.stubGlobal('fetch', fetchMock)
    mount('arena.drive.manual_speed')
    const thumb = screen.getByRole('slider')
    thumb.focus()
    fireEvent.keyDown(thumb, { key: 'ArrowRight' })
    expect(send).toHaveBeenCalledWith({ t: 'patch', path: 'arena.drive.manual_speed', value: 0.19 })
    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
    const req = fetchMock.mock.calls[0] as unknown as [Request]
    expect(req[0].method).toBe('PATCH')
    expect(await req[0].json()).toEqual({ arena: { drive: { manual_speed: 0.19 } } })
  })
})

describe('wirePatch', () => {
  it('sends the whole array when the path goes through an index', () => {
    expect(wirePatch(settings, 'arena.lighting.lights.1.size', 3)).toEqual({
      path: 'arena.lighting.lights',
      value: [{ size: 1 }, { size: 3 }],
    })
    expect(wirePatch(settings, 'arena.drive.manual_speed', 0.2)).toEqual({ path: 'arena.drive.manual_speed', value: 0.2 })
  })
})
