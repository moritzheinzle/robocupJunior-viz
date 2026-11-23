import { Box, Camera, ClipboardCheck, Columns2, Map as MapIcon, PanelRight, Pause, Play, RotateCcw } from 'lucide-react'
import { HeaderActions, StatusSlot } from '../../app/slots'
import { useUi } from '../../app/uiStore'
import type { components } from '../../api/schema'
import { patchSettings, useSettings } from '../../api/queries/settings'
import { Button, IconButton, Segmented, Select, SplitPane } from '../../ds'
import { formatMs } from '../../lib/format'
import { resolveField } from '../../lib/useSchemaField'
import { useLatency } from '../../ws/input'
import { useTopic } from '../../ws/topics'
import { resetRobot, toggleAuto } from './actions'
import { useArena, type ViewMode } from './arenaStore'
import { CamStrip } from './CamStrip'
import { EvalDrawer } from './eval/EvalDrawer'
import { useEvalMigration, useEvalUi } from './eval/evalStore'
import { Inspector } from './inspector/Inspector'
import { MapView } from './map/MapView'
import { ReplayBar } from './ReplayBar'
import { Viewport3D } from './Viewport3D'
import s from './Arena.module.css'
export { ArenaCommands } from './commands'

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
            <SplitPane direction="vertical" fixed="second" collapsed={!cams} storageKey="arena.cams" defaultSize={180} min={110} max={560} className={s.camSplit}>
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
              {cams ? <CamStrip /> : null}
            </SplitPane>
            {evalOpen ? <EvalDrawer /> : null}
          </SplitPane>
        </div>
        {inspector && <Inspector />}
      </div>
    </div>
  )
}

