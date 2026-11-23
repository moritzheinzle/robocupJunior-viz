import { Box, Camera, ClipboardCheck, Columns2, Map as MapIcon, PanelRight, Pause, Play, RotateCcw } from 'lucide-react'
import { useEffect } from 'react'
import { HeaderActions, StatusSlot } from '../../app/slots'
import { useUi } from '../../app/uiStore'
import type { components } from '../../api/schema'
import { getPath, patchSettings, settingsQuery, useSettings } from '../../api/queries/settings'
import { Button, IconButton, Segmented, Select, SplitPane } from '../../ds'
import { formatMs } from '../../lib/format'
import { navigate } from 'wouter/use-browser-location'
import { queryClient } from '../../api/queryClient'
import { registerCommand } from '../../lib/commands'
import { resolveField } from '../../lib/useSchemaField'
import { useLatency } from '../../ws/input'
import { useTopic } from '../../ws/topics'
import { blinkNow, centerCamera, clearMap, lensReset, resetRobot, toggleAuto, toggleFollow, toggleReplay } from './actions'
import { useArena, type ViewMode } from './arenaStore'
import { CamStrip } from './CamStrip'
import { registerEvalCommands } from './eval/commands'
import { EvalDrawer } from './eval/EvalDrawer'
import { useEvalMigration, useEvalUi } from './eval/evalStore'
import { Inspector } from './inspector/Inspector'
import { MapView } from './map/MapView'
import { ReplayBar } from './ReplayBar'
import { Viewport3D } from './Viewport3D'
import s from './Arena.module.css'

type ArenaState = components['schemas']['ArenaState']

const SPEED_PRESETS = [1, 2, 3, 5, 10, 20]

function SpeedSelect() {
  const { data } = useSettings()
  const spec = resolveField('arena.sim_speed')
  const cur = data?.arena.sim_speed ?? 1
  const vals = SPEED_PRESETS.filter((v) => (spec?.min == null || v >= spec.min) && (spec?.max == null || v <= spec.max))
  if (!vals.includes(cur)) vals.push(cur)
  vals.sort((a, b) => a - b)
  return (
    <Select
      size="sm"
      className={s.speed}
      aria-label="Simulation speed"
      value={String(cur)}
      options={vals.map((v) => ({ value: String(v), label: `${v}x` }))}
      onChange={(v) => void patchSettings('arena.sim_speed', Number(v))}
    />
  )
}

const VIEW_OPTIONS = [
  { value: '3d', label: '3D', icon: <Box />, title: '3D view' },
  { value: '2d', label: '2D', icon: <MapIcon />, title: '2D map' },
  { value: 'split', label: 'Split', icon: <Columns2 />, title: 'Split view' },
] satisfies { value: ViewMode; label: string; icon: React.ReactNode; title: string }[]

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

export function Arena() {
  const state = useTopic<ArenaState>('arena.state')
  const view = useArena((a) => a.view)
  const setView = useArena((a) => a.setView)
  const cams = useArena((a) => a.cams)
  const inspector = useUi((u) => u.rightPanel)
  const evalOpen = useEvalUi((e) => e.open)
  useEvalMigration()
  const latency = useLatency((l) => l.avg)
  const auto = state?.nav.auto ?? false


  const cov = state?.coverage
  const vic = state?.victims

  return (
    <div className={s.arena}>
      <HeaderActions>
        <Segmented<ViewMode> size="sm" aria-label="View mode" value={view} onChange={setView} options={VIEW_OPTIONS} />
        <div className={s.spacer} />
        <IconButton label="Fisheye cameras" icon={<Camera />} keys="C" active={cams} onClick={() => useArena.getState().toggleCams()} size="sm" variant="default" />
        <IconButton label="Evaluation" icon={<ClipboardCheck />} keys="E" active={evalOpen} onClick={() => useEvalUi.getState().toggle()} size="sm" variant="default" data-testid="eval-toggle" />
        <IconButton label="Inspector" icon={<PanelRight />} keys="]" active={inspector} onClick={() => useUi.getState().toggleRightPanel()} size="sm" variant="default" data-testid="inspector-toggle" />
        <SpeedSelect />
        <Button size="sm" icon={<RotateCcw />} onClick={() => void resetRobot()} data-testid="arena-reset">
          Reset
        </Button>
        <Button size="sm" variant={auto ? 'default' : 'primary'} icon={auto ? <Pause /> : <Play />} onClick={() => void toggleAuto()} data-testid="arena-auto">
          {auto ? 'Pause' : 'Auto-explore'}
        </Button>
      </HeaderActions>
      <StatusSlot>
        <span className="tnum" data-testid="arena-nav">
          {state?.nav.state ?? '–'}
        </span>
        {cov && <span className="tnum">Coverage {Math.round(cov.pct)}%</span>}
        {vic && (
          <span className="tnum">
            Victims {vic.mapped}/{vic.total}
          </span>
        )}
        <span className="tnum" data-testid="latency" title="Key to frame latency (average)">
          Key→frame {formatMs(latency)}
        </span>
      </StatusSlot>

      <div className={s.body}>
        <div className={s.left}>
          <SplitPane direction="vertical" fixed="second" collapsed={!evalOpen} storageKey="arena.eval" defaultSize={340} min={220} max={640} className={s.evalSplit}>
            <div className={s.stack}>
          <div className={s.stage}>
            <div className={s.views}>
            {view === '3d' && <Viewport3D />}
            {view === '2d' && (
              <div className={s.mapFrame}>
                <MapView />
              </div>
            )}
            {view === 'split' && (
              <SplitPane storageKey="arena.split" defaultSize={520} min={240} max={1400} className={s.split}>
                <Viewport3D />
                <div className={s.mapFrame}>
                  <MapView />
                </div>
              </SplitPane>
            )}
            </div>
            <ReplayBar />
          </div>
          {cams && <CamStrip />}
            </div>
            {evalOpen ? <EvalDrawer /> : null}
          </SplitPane>
        </div>
        {inspector && <Inspector />}
      </div>
    </div>
  )
}

