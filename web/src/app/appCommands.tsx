import { Activity, Keyboard, LayoutPanelLeft, Moon, PanelLeft, PanelRight, Play, Search, Settings } from 'lucide-react'
import { navigate } from 'wouter/use-browser-location'
import { isDevServer } from '../api/queries/meta'
import { startDemoJob } from '../api/queries/jobs'
import { resetSplitSizes, toggleTheme } from '../ds'
import { registerCommands, type Command } from '../lib/commands'
import { isEditableTarget, registerHotkey } from '../lib/hotkeys'
import { SECTIONS } from './routes'
import { useUi } from './uiStore'

const ui = () => useUi.getState()

/** Shell-level commands and hotkeys: navigation, palette, cheat sheet, panels, theme, dev helpers. */
export function registerAppCommands(): () => void {
  const nav: Command[] = SECTIONS.map((s) => ({
    id: `nav.${s.id}`,
    title: `Go to ${s.title}`,
    group: 'Navigation',
    hotkey: s.key,
    icon: s.icon,
    run: () => navigate(s.path),
  }))
  const general: Command[] = [
    {
      id: 'palette.toggle',
      title: 'Open command palette',
      group: 'General',
      hotkey: 'Mod+K',
      icon: <Search />,
      run: () => ui().setPaletteOpen(!ui().paletteOpen),
    },
    {
      id: 'help.shortcuts',
      title: 'Show keyboard shortcuts',
      group: 'General',
      hotkey: '?',
      icon: <Keyboard />,
      run: () => ui().setHelpOpen(true),
    },
    { id: 'theme.toggle', title: 'Toggle light/dark theme', group: 'General', icon: <Moon />, run: toggleTheme },
    {
      id: 'settings.open',
      title: 'Open settings',
      group: 'General',
      icon: <Settings />,
      run: () => ui().setSettingsOpen(true),
    },
    {
      id: 'stats.open',
      title: 'View backend stats',
      group: 'General',
      icon: <Activity />,
      keywords: ['fps', 'cpu', 'memory', 'rss', 'perf', 'gpu', 'telemetry'],
      run: () => ui().setStatsOpen(true),
    },
    {
      id: 'panel.left',
      title: 'Toggle left panel',
      group: 'General',
      hotkey: '[',
      icon: <PanelLeft />,
      run: () => ui().toggleLeftPanel(),
    },
    {
      id: 'panel.right',
      title: 'Toggle right panel',
      group: 'General',
      hotkey: ']',
      icon: <PanelRight />,
      run: () => ui().toggleRightPanel(),
    },
    {
      id: 'layout.reset',
      title: 'Reset panel layout',
      group: 'General',
      icon: <LayoutPanelLeft />,
      keywords: ['panels', 'split', 'sizes', 'dock'],
      run: () => {
        resetSplitSizes()
        useUi.setState({ leftPanel: true, rightPanel: true })
        location.reload()
      },
    },
    {
      id: 'dev.demoJob',
      title: 'Start demo job',
      group: 'General',
      icon: <Play />,
      keywords: ['dev', 'process', 'jobs'],
      when: isDevServer,
      run: () => {
        void startDemoJob('process')
        ui().setJobsOpen(true)
      },
    },
  ]
  const offEsc = registerHotkey({
    id: 'escape.blur',
    combo: 'Escape',
    scope: 'global',
    description: 'Leave the focused field',
    allowInInput: true,
    when: () => isEditableTarget(document.activeElement),
    run: () => (document.activeElement as HTMLElement).blur(),
  })
  const off = registerCommands([...general, ...nav])
  return () => {
    off()
    offEsc()
  }
}
