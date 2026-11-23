import { useEffect } from 'react'
import { useUi } from '../../app/uiStore'
import { getPath, patchSettings, settingsQuery } from '../../api/queries/settings'
import { navigate } from 'wouter/use-browser-location'
import { queryClient } from '../../api/queryClient'
import { registerCommand } from '../../lib/commands'
import { blinkNow, centerCamera, clearMap, lensReset, resetRobot, toggleAuto, toggleFollow, toggleReplay } from './actions'
import { useArena } from './arenaStore'
import { registerEvalCommands } from './eval/commands'

const NAV_ARENA = '/arena'
/** Run an Arena view command; from another section it first switches to the Arena (the palette works everywhere). */
const inArena = (fn: () => void) => () => {
  if (!location.pathname.startsWith(NAV_ARENA)) navigate(NAV_ARENA)
  fn()
}

/** Palette commands and hotkeys of the Arena (mounted once in the shell, so they work from every section). Keys only act in the Arena scope. */
export function ArenaCommands(): null {
  useEffect(() => {
    const st = useArena.getState
    const ui = useUi.getState
    const section = { hotkeyScope: 'section:arena' } as const
    const setting = (path: string, on?: boolean) => async () => {
      const cur = getPath(await queryClient.fetchQuery(settingsQuery), path)
      await patchSettings(path, on ?? !cur)
    }
    const offs = [
      registerCommand({ id: 'arena.auto', title: 'Toggle auto-explore', group: 'Arena', hotkey: 'Space', ...section, run: () => void toggleAuto() }),
      registerCommand({ id: 'arena.reset', title: 'Reset robot to spawn', group: 'Arena', hotkey: 'R', ...section, run: () => void resetRobot() }),
      registerCommand({ id: 'arena.cams', title: 'Show/hide fisheye cameras', group: 'Arena', hotkey: 'C', ...section, run: inArena(() => st().toggleCams()) }),
      registerCommand({ id: 'arena.follow', title: 'Toggle follow camera', group: 'Arena', hotkey: 'F', ...section, run: () => void toggleFollow() }),
      registerCommand({ id: 'arena.view.cycle', title: 'Cycle view mode (3D, 2D, split)', group: 'Arena', hotkey: 'V', ...section, run: inArena(() => st().cycleView()) }),
      registerCommand({ id: 'arena.view.3d', title: 'View: 3D', group: 'Arena', hotkey: 'Alt+1', ...section, run: inArena(() => st().setView('3d')) }),
      registerCommand({ id: 'arena.view.2d', title: 'View: 2D map', group: 'Arena', hotkey: 'Alt+2', ...section, run: inArena(() => st().setView('2d')) }),
      registerCommand({ id: 'arena.view.split', title: 'View: split 3D | 2D', group: 'Arena', hotkey: 'Alt+3', ...section, run: inArena(() => st().setView('split')) }),
      // `]` itself is the global "toggle right panel" binding
      registerCommand({ id: 'arena.inspector', title: 'Show/hide inspector', group: 'Arena', run: inArena(() => ui().toggleRightPanel()) }),
      registerCommand({ id: 'arena.detections', title: 'Show/hide detection overlay', group: 'Arena', run: inArena(() => st().toggleDetections()) }),
      registerCommand({ id: 'arena.center', title: 'Center camera on maze', group: 'Arena', run: () => void centerCamera() }),
      registerCommand({ id: 'arena.blink', title: 'Blink now (victim signal)', group: 'Arena', run: () => void blinkNow() }),
      registerCommand({ id: 'arena.blink.toggle', title: 'Toggle victim stand & blink', group: 'Arena', run: () => void setting('arena.signal.enable')() }),
      registerCommand({ id: 'arena.rays', title: 'Show/hide ToF rays', group: 'Arena', run: () => void setting('arena.show_debug_rays')() }),
      registerCommand({ id: 'arena.slam3d', title: 'Show/hide 3D SLAM map', group: 'Arena', run: () => void setting('arena.show_3d_map')() }),
      registerCommand({ id: 'arena.clearMap', title: 'Clear SLAM map', group: 'Arena', run: () => void clearMap() }),
      registerCommand({ id: 'arena.lens.reset', title: 'Reset lens defaults', group: 'Arena', run: () => void lensReset() }),
      registerCommand({ id: 'arena.replay.toggle', title: 'Play/pause recorded run', group: 'Arena', run: () => void toggleReplay() }),
      ...(['drive', 'scene', 'lights', 'lens'] as const).map((tab) =>
        registerCommand({ id: `arena.tab.${tab}`, title: `Inspector: ${tab[0].toUpperCase()}${tab.slice(1)} tab`, group: 'Arena', run: inArena(() => {
          st().setTab(tab)
          if (!ui().rightPanel) ui().toggleRightPanel()
        }),
      }),
      ),
    ]
    offs.push(registerEvalCommands(inArena))
    return () => offs.forEach((o) => o())
  }, [])
  return null
}
