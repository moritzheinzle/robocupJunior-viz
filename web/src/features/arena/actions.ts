import { toast } from '../../ds'
import { api } from '../../api/client'
import { refreshSettings } from '../../api/queries/settings'
import { sendInput } from '../../ws/input'

/** Arena commands shared by the header, the inspector, the replay bar and the palette. */

export const toggleAuto = () => sendInput({ t: 'input.auto' })
export const resetRobot = () => sendInput({ t: 'input.reset' })

async function call(p: Promise<{ error?: unknown; response: Response }>, what: string): Promise<void> {
  const { error, response } = await p
  if (error || !response.ok) {
    let detail = ''
    try {
      detail = String((error as { detail?: unknown } | undefined)?.detail ?? '')
    } catch {
      /* ignore */
    }
    toast.error(detail || `${what} failed`)
  }
}

export const blinkNow = (label: 'happy' | 'sad' | 'neutral' | 'cognitive' = 'happy') =>
  call(api.POST('/api/arena/robot/blink', { body: { label } }), 'Blink')
export const clearMap = () => call(api.POST('/api/arena/robot/clear-map'), 'Clear map')
export const centerCamera = async () => {
  await call(api.POST('/api/arena/camera/center'), 'Center camera')
  void refreshSettings()
}
export const toggleFollow = async () => {
  await call(api.POST('/api/arena/camera/follow', { body: {} }), 'Follow camera')
  void refreshSettings()
}
export const addLight = async () => {
  await call(api.POST('/api/arena/lights'), 'Add light')
  void refreshSettings()
}
export const removeLight = async (idx: number) => {
  await call(api.DELETE('/api/arena/lights/{idx}', { params: { path: { idx } } }), 'Remove light')
  void refreshSettings()
}
export const lensReset = async () => {
  await call(api.POST('/api/arena/lens/reset'), 'Reset lens')
  void refreshSettings()
}
export const lensLoad = async (path: string) => {
  await call(api.POST('/api/arena/lens/load', { body: { path } }), 'Load calibration')
  void refreshSettings()
}
export const lensSave = (path: string) => call(api.POST('/api/arena/lens/save', { body: { path } }), 'Save calibration')

export const replayPlay = () => call(api.POST('/api/arena/replay/play'), 'Replay')
export const replayPause = () => call(api.POST('/api/arena/replay/pause'), 'Replay')
export const replaySeek = (idx: number) => call(api.POST('/api/arena/replay/seek', { body: { idx } }), 'Replay seek')

/** Palette: play or pause the loaded recording (no-op without one). */
export async function toggleReplay(): Promise<void> {
  const { data } = await api.GET('/api/arena/replay')
  if (!data?.loaded) return void toast.error('No recorded run loaded')
  await (data.playing ? replayPause() : replayPlay())
}
