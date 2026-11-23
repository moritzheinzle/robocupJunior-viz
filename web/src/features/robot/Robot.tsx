import { useEffect } from 'react'
import { Redirect, useRoute } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Tabs } from '../../ds'
import { CalibrateTab } from './Calibrate'
import { ConnectionCard, LinksCard } from './ConnectionCard'
import { DeployTab } from './Deploy'
import { useRobotStatus } from './api'
import { PowerCard, PowerDialog } from './Power'
import { StreamerCard, VisionStreamCard } from './StreamerCard'
import { useRobot } from './store'
import s from './Robot.module.css'
import { ROBOT_TABS, isTab } from './commands'
export { RobotCommands } from './commands'


function Overview({ setup }: { setup: boolean }) {
  return (
    <div className={s.tabGrid}>
      <div className={s.col}>
        <ConnectionCard setup={setup} />
        {!setup && <LinksCard />}
        {!setup && <PowerCard />}
      </div>
      {!setup && (
        <div className={s.col}>
          <VisionStreamCard />
          <StreamerCard />
        </div>
      )}
    </div>
  )
}


export function RobotScreen() {
  const [, params] = useRoute<{ tab?: string }>('/robot/:tab')
  const tab = params?.tab
  const { status } = useRobotStatus()
  const power = useRobot((r) => r.powerAction)
  const ask = useRobot((r) => r.askPower)
  // wait for the first status so a configured robot never flashes the setup state
  const setup = status != null && !status.configured
  useEffect(() => () => useRobot.getState().askPower(null), [])
  if (!isTab(tab)) return <Redirect to="/robot/overview" replace />
  return (
    <div className={s.screen} data-testid="robot-screen">
      <Tabs value={tab} onChange={(v) => navigate(`/robot/${v}`)} items={ROBOT_TABS.map((t) => ({ value: t.value, label: t.label }))} className={s.tabs} />
      <div className={s.tabBody}>
        <div className={s.scroll}>{tab === 'overview' ? <Overview setup={setup} /> : tab === 'deploy' ? <DeployTab /> : <CalibrateTab />}</div>
      </div>
      {power && <PowerDialog action={power} onClose={() => ask(null)} />}
    </div>
  )
}
