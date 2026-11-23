import { useEffect } from 'react'
import { Redirect, Route, Switch, useLocation } from 'wouter'
import { Arena, ArenaCommands } from '../features/arena/Arena'
import { Data, DataCommands } from '../features/data/Data'
import { MazeCommands } from '../features/maze/commands'
import { Maze } from '../features/maze/Maze'
import { PipelineCommands } from '../features/pipeline/PipelineCommands'
import { RobotCommands, RobotScreen } from '../features/robot/Robot'
import { Runs, RunsCommands } from '../features/runs/Runs'
import { TrainCommands, TrainScreen } from '../features/train/TrainScreen'
import { Vision, VisionCommands } from '../features/vision/Vision'
import { SectionPlaceholder } from '../features/sections/Placeholder'
import { setSectionScope } from '../lib/hotkeys'
import { HelpDialog } from './HelpDialog'
import { Header } from './Header'
import { Palette } from './Palette'
import { Rail } from './Rail'
import { DEFAULT_PATH, SECTIONS, sectionForPath } from './routes'
import { SettingsDialog } from './SettingsDialog'
import { StatusBar } from './StatusBar'
import s from './Shell.module.css'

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
                {sec.id === 'arena' ? <Arena /> : sec.id === 'maze' ? <Maze /> : sec.id === 'data' ? <Data /> : sec.id === 'train' ? <TrainScreen /> : sec.id === 'vision' ? <Vision /> : sec.id === 'runs' ? <Runs /> : sec.id === 'robot' ? <RobotScreen /> : <SectionPlaceholder section={sec} />}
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
      <Palette />
      <HelpDialog />
      <SettingsDialog />
    </div>
  )
}
