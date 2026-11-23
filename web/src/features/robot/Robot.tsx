import { Camera, Plug, Play, Power, RefreshCw, Rocket, RotateCw, Square, Trash2, Unplug } from 'lucide-react'
import { useEffect } from 'react'
import { Redirect, useRoute } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Tabs, toast } from '../../ds'
import { registerCommands } from '../../lib/commands'
import { CalibrateTab, startCalibRun } from './Calibrate'
import { ConnectionCard, LinksCard } from './ConnectionCard'
import { DeployTab, runDeploy } from './Deploy'
import { connectLink, disconnectLink, streamerAction, useRobotStatus } from './api'
import { deployBlocker, POWER, type PowerAction } from './model'
import { PowerCard, PowerDialog } from './Power'
import { StreamerCard, VisionStreamCard } from './StreamerCard'
import { useRobot } from './store'
import s from './Robot.module.css'

export const ROBOT_TABS = [
  { value: 'overview', label: 'Overview' },
  { value: 'deploy', label: 'Deploy' },
  { value: 'calibrate', label: 'Calibrate' },
] as const
type Tab = (typeof ROBOT_TABS)[number]['value']
const isTab = (t: string | undefined): t is Tab => ROBOT_TABS.some((x) => x.value === t)
const onTab = (tab: Tab) => () => location.pathname === `/robot/${tab}`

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

/** Palette commands and hotkeys of the Robot section (mounted once in the shell). Power commands only open the confirm dialog. */
export function RobotCommands(): null {
  useEffect(() => {
    const section = { hotkeyScope: 'section:robot' } as const
    const go = (tab: Tab) => navigate(`/robot/${tab}`)
    const power = (a: PowerAction) => () => {
      go('overview')
      useRobot.getState().askPower(a)
    }
    const report = (what: string, r: { ok: boolean; message?: string }) => {
      if (!r.ok) toast.error(`${what}: ${r.message ?? 'failed'}`)
    }
    return registerCommands([
      { id: 'robot.go.overview', title: 'Go to Robot: Overview', group: 'Robot', icon: <Plug />, run: () => go('overview') },
      { id: 'robot.go.deploy', title: 'Go to Robot: Deploy', group: 'Robot', icon: <Rocket />, run: () => go('deploy') },
      { id: 'robot.go.calibrate', title: 'Go to Robot: Calibrate', group: 'Robot', icon: <Camera />, run: () => go('calibrate') },
      { id: 'robot.connect.vision', title: 'Robot: connect vision streamer', group: 'Robot', icon: <Plug />, run: () => void connectLink('vision').then((r) => report('Connect', r.ok ? r : { ok: false, message: r.message })) },
      { id: 'robot.connect.calib', title: 'Robot: connect calibration server', group: 'Robot', icon: <Plug />, run: () => void connectLink('calib').then((r) => report('Connect', r.ok ? r : { ok: false, message: r.message })) },
      { id: 'robot.disconnect.vision', title: 'Robot: disconnect vision streamer', group: 'Robot', icon: <Unplug />, run: () => void disconnectLink('vision') },
      { id: 'robot.disconnect.calib', title: 'Robot: disconnect calibration server', group: 'Robot', icon: <Unplug />, run: () => void disconnectLink('calib') },
      { id: 'robot.streamer.start', title: 'Robot: start streamer', group: 'Robot', icon: <Play />, run: () => void streamerAction('start').then((r) => report('Start streamer', r.ok ? { ok: r.data.ok, message: r.data.message } : r)) },
      { id: 'robot.streamer.stop', title: 'Robot: stop streamer', group: 'Robot', icon: <Square />, run: () => void streamerAction('stop').then((r) => report('Stop streamer', r.ok ? { ok: r.data.ok, message: r.data.message } : r)) },
      { id: 'robot.streamer.refresh', title: 'Robot: refresh streamer status', group: 'Robot', icon: <RefreshCw />, hotkey: 'R', ...section, when: onTab('overview'), run: () => void streamerAction('refresh').then((r) => report('Refresh', r.ok ? { ok: r.data.ok, message: r.data.message } : r)) },
      {
        id: 'robot.deploy.start',
        title: 'Robot: deploy with the current selection',
        group: 'Robot',
        icon: <Rocket />,
        hotkey: 'Mod+Enter',
        ...section,
        when: onTab('deploy'),
        run: () => {
          go('deploy')
          const blocker = deployBlocker(useRobot.getState().deployForm, true)
          if (blocker) return void toast.error(blocker)
          void runDeploy().then((e) => e && toast.error(e))
        },
      },
      {
        id: 'robot.calib.capture',
        title: 'Robot: capture a calibration frame',
        group: 'Robot',
        icon: <Camera />,
        hotkey: 'C',
        ...section,
        when: onTab('calibrate'),
        run: () => document.querySelector<HTMLButtonElement>('[data-testid=calib-capture-btn]')?.click(),
      },
      {
        id: 'robot.calib.auto',
        title: 'Robot: toggle auto-capture',
        group: 'Robot',
        icon: <Camera />,
        hotkey: 'A',
        ...section,
        when: onTab('calibrate'),
        run: () => useRobot.getState().setAutoCapture(!useRobot.getState().autoCapture),
      },
      {
        id: 'robot.calib.run',
        title: 'Robot: run calibration',
        group: 'Robot',
        icon: <Play />,
        hotkey: 'Mod+Enter',
        ...section,
        when: onTab('calibrate'),
        run: () => void startCalibRun().then((e) => e && toast.error(e)),
      },
      { id: 'robot.calib.clear', title: 'Robot: clear captured calibration images…', group: 'Robot', icon: <Trash2 />, run: () => (go('calibrate'), useRobot.getState().askClear(true)) },
      { id: 'robot.power.reboot', title: `Robot: ${POWER.reboot.label.toLowerCase()}…`, group: 'Robot', icon: <RotateCw />, keywords: ['power', 'restart'], run: power('reboot') },
      { id: 'robot.power.shutdown', title: `Robot: ${POWER.shutdown.label.toLowerCase()}…`, group: 'Robot', icon: <Power />, keywords: ['power', 'off'], run: power('shutdown') },
      { id: 'robot.power.restart_stream', title: `Robot: ${POWER.restart_stream.label.toLowerCase()}…`, group: 'Robot', icon: <RefreshCw />, keywords: ['power'], run: power('restart_stream') },
    ])
  }, [])
  return null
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
