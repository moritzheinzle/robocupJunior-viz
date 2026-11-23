import { lazy, Suspense, useEffect, type ComponentType } from 'react'
import { Redirect, Route, Switch, useLocation } from 'wouter'
import { ArenaCommands } from '../features/arena/commands'
import { DriveCommands } from '../features/drive/commands'
import { DriveDock } from '../features/drive/DriveDock'
import { DataCommands } from '../features/data/commands'
import { MazeCommands } from '../features/maze/commands'
import { PipelineCommands } from '../features/pipeline/PipelineCommands'
import { RobotCommands } from '../features/robot/commands'
import { RunsCommands } from '../features/runs/commands'
import { TrainCommands } from '../features/train/commands'
import { VisionCommands } from '../features/vision/commands'
import { SectionPlaceholder } from '../features/sections/Placeholder'
import { setSectionScope } from '../lib/hotkeys'
import { HelpDialog } from './HelpDialog'
import { BackendStatsDialog } from './BackendStatsDialog'
import { Header } from './Header'
import { Palette } from './Palette'
import { Rail } from './Rail'
import { DEFAULT_PATH, SECTIONS, sectionForPath } from './routes'
import { SettingsDialog } from './SettingsDialog'
import { StatusBar } from './StatusBar'
import s from './Shell.module.css'

const lazyNamed = <K extends string>(load: () => Promise<Record<K, ComponentType>>, name: K) =>
  lazy(() => load().then((m) => ({ default: m[name] })))

/** Each section screen is its own chunk; commands stay in the main bundle so the palette and hotkeys work everywhere. */
const SCREENS: Record<string, ComponentType> = {
  arena: lazyNamed(() => import('../features/arena/Arena'), 'Arena'),
  maze: lazyNamed(() => import('../features/maze/Maze'), 'Maze'),
  data: lazyNamed(() => import('../features/data/Data'), 'Data'),
  train: lazyNamed(() => import('../features/train/TrainScreen'), 'TrainScreen'),
  vision: lazyNamed(() => import('../features/vision/Vision'), 'Vision'),
  runs: lazyNamed(() => import('../features/runs/Runs'), 'Runs'),
  robot: lazyNamed(() => import('../features/robot/Robot'), 'RobotScreen'),
  benchmark: lazyNamed(() => import('../features/benchmark/Benchmark'), 'Benchmark'),
}

function Screen({ id }: { id: string }) {
  const C = SCREENS[id]
  return (
    <Suspense fallback={<div className={s.loading} aria-busy="true" />}>
      <C />
    </Suspense>
  )
}

export function Shell() {
  const [path] = useLocation()
  const section = sectionForPath(path)?.id ?? null
  useEffect(() => {
    setSectionScope(section)
    return () => setSectionScope(null)
  }, [section])
  return (
    <div className={s.shell}>
      <Rail />
      <div className={s.col}>
        <Header />
        <main className={s.main}>
          <Switch>
            {SECTIONS.map((sec) => (
              <Route key={sec.id} path={`/${sec.id}/*?`}>
                {SCREENS[sec.id] ? <Screen id={sec.id} /> : <SectionPlaceholder section={sec} />}
              </Route>
            ))}
            <Route>
              <Redirect to={DEFAULT_PATH} replace />
            </Route>
          </Switch>
        </main>
        <StatusBar />
      </div>
      <ArenaCommands />
      <MazeCommands />
      <DataCommands />
      <TrainCommands />
      <VisionCommands />
      <RunsCommands />
      <RobotCommands />
      <PipelineCommands />
      <DriveCommands />
      <DriveDock />
      <Palette />
      <HelpDialog />
      <SettingsDialog />
      <BackendStatsDialog />
    </div>
  )
}
