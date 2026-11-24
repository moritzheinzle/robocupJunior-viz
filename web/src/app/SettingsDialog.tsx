import { useEffect, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Copy, Monitor, Moon, RotateCcw, Sun } from 'lucide-react'
import { api } from '../api/client'
import {
  Button,
  Dialog,
  PropRow,
  Section,
  Segmented,
  Stack,
  Switch,
  getThemeChoice,
  setTheme,
  toast,
  useTheme,
  type ThemeChoice,
} from '../ds'
import { useScope } from '../lib/hotkeys'
import { useDrive } from '../features/drive/driveStore'
import { getStoredBackendUrl, normalizeBackendUrl, setStoredBackendUrl } from '../lib/serverConfig'
import { FRONTEND_VERSION, isVersionMismatch } from '../lib/version'
import { useUi } from './uiStore'

const LINUX_CMD = 'uv run rcj-sim --no-browser --gl egl --host 127.0.0.1 --port 8000'
const WINDOWS_CMD = 'uv run rcj-sim --no-browser --gl glfw --host 0.0.0.0 --port 8000'
const TUNNEL_CMD = 'ssh -L 8000:127.0.0.1:8000 user@server'

/** App-level settings: theme + backend server connection & deployment info. */
export function SettingsDialog() {
  const open = useUi((u) => u.settingsOpen)
  const setOpen = useUi((u) => u.setSettingsOpen)
  const driveOn = useDrive((d) => d.on)
  useScope('dialog', open)
  useTheme() // re-render when the theme changes

  const [urlInput, setUrlInput] = useState(() => getStoredBackendUrl())
  useEffect(() => {
    if (open) setUrlInput(getStoredBackendUrl())
  }, [open])

  const meta = useQuery({
    queryKey: ['meta'],
    queryFn: async () => (await api.GET('/api/meta')).data ?? null,
    enabled: open,
    staleTime: 10_000,
  })

  const applyBackendUrl = () => {
    const trimmed = urlInput.trim()
    if (trimmed && !normalizeBackendUrl(trimmed)) {
      toast.error('Enter a valid http:// or https:// URL (or leave empty for same origin)')
      return
    }
    setStoredBackendUrl(trimmed)
    location.reload()
  }

  const resetBackendUrl = () => {
    setStoredBackendUrl('')
    location.reload()
  }

  const copyText = async (text: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text)
      toast.success(`Copied ${label}`)
    } catch {
      toast.error('Clipboard unavailable')
    }
  }

  const stored = getStoredBackendUrl()

  return (
    <Dialog open={open} onOpenChange={setOpen} title="Settings" width={480}>
      <Stack gap={4}>
        <Section title="Appearance">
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
          <PropRow label="Global WASD" hint="Steer the robot with WASD/arrows in every section (hotkey: `).">
            <Switch
              aria-label="Global WASD drive mode"
              checked={driveOn}
              onChange={(v) => useDrive.getState().setOn(v)}
            />
          </PropRow>
        </Section>

        <Section title="Backend Server">
          <PropRow label="Backend URL" hint="Leave empty to use the current origin (recommended with SSH tunnel).">
            <Stack row gap={2} align="center">
              <input
                type="url"
                aria-label="Backend URL"
                placeholder={typeof location !== 'undefined' ? location.origin : 'http://127.0.0.1:8000'}
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') applyBackendUrl()
                }}
                style={{
                  flex: 1,
                  minWidth: 0,
                  height: 28,
                  padding: '0 8px',
                  borderRadius: 'var(--radius)',
                  border: '1px solid var(--border)',
                  background: 'var(--surface)',
                  color: 'var(--text)',
                  fontFamily: 'var(--font-mono)',
                  fontSize: 'var(--text-xs)',
                }}
              />
              <Button size="sm" variant="primary" onClick={applyBackendUrl}>
                Apply
              </Button>
              {stored && (
                <Button size="sm" icon={<RotateCcw />} title="Use same origin" onClick={resetBackendUrl}>
                  Reset
                </Button>
              )}
            </Stack>
          </PropRow>

          <PropRow label="Frontend">
            <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
              v{FRONTEND_VERSION}
              {isVersionMismatch(meta.data?.version) ? ` (server: v${meta.data?.version})` : ''}
            </span>
          </PropRow>

          {meta.data && (
            <>
              <PropRow label="Server">
                <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                  v{meta.data.version} ({meta.data.git_sha.slice(0, 7)}) · {meta.data.gl_backend.toUpperCase()}
                </span>
              </PropRow>
              <PropRow label="GPU Renderer">
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                  {meta.data.gl.renderer || 'unknown'}
                </span>
              </PropRow>
            </>
          )}
        </Section>

        <Section title="Headless Server Deploy">
          <PropRow label="Linux (EGL)">
            <Stack row gap={2} align="center">
              <code style={{ flex: 1, fontSize: 'var(--text-xs)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {LINUX_CMD}
              </code>
              <Button size="sm" icon={<Copy />} onClick={() => void copyText(LINUX_CMD, 'Linux command')} />
            </Stack>
          </PropRow>
          <PropRow label="Windows (GLFW)">
            <Stack row gap={2} align="center">
              <code style={{ flex: 1, fontSize: 'var(--text-xs)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {WINDOWS_CMD}
              </code>
              <Button size="sm" icon={<Copy />} onClick={() => void copyText(WINDOWS_CMD, 'Windows command')} />
            </Stack>
          </PropRow>
          <PropRow label="SSH Tunnel">
            <Stack row gap={2} align="center">
              <code style={{ flex: 1, fontSize: 'var(--text-xs)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {TUNNEL_CMD}
              </code>
              <Button size="sm" icon={<Copy />} onClick={() => void copyText(TUNNEL_CMD, 'SSH tunnel command')} />
            </Stack>
          </PropRow>
        </Section>
      </Stack>
    </Dialog>
  )
}
