import { Monitor, Moon, Sun } from 'lucide-react'
import { Dialog, PropRow, Segmented, getThemeChoice, setTheme, useTheme, type ThemeChoice } from '../ds'
import { useScope } from '../lib/hotkeys'
import { useUi } from './uiStore'

/** App-level settings. Only the theme for now; persisted server-side settings land with their sections. */
export function SettingsDialog() {
  const open = useUi((u) => u.settingsOpen)
  const setOpen = useUi((u) => u.setSettingsOpen)
  useScope('dialog', open)
  useTheme() // re-render when the theme changes
  return (
    <Dialog open={open} onOpenChange={setOpen} title="Settings" width={420}>
      <PropRow label="Theme">
        <Segmented<ThemeChoice>
          aria-label="Theme"
          value={getThemeChoice()}
          onChange={setTheme}
          options={[
            { value: 'light', label: 'Light', icon: <Sun />, title: 'Light' },
            { value: 'dark', label: 'Dark', icon: <Moon />, title: 'Dark' },
            { value: 'system', label: 'System', icon: <Monitor />, title: 'System' },
          ]}
        />
      </PropRow>
    </Dialog>
  )
}
