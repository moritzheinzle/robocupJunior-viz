import { Camera, Database, FlaskConical, FolderOpen, Play, Search } from 'lucide-react'
import { useEffect } from 'react'
import { navigate } from 'wouter/use-browser-location'
import { registerCommand, registerCommands, type Command } from '../../lib/commands'
import { useExplore } from './explore/store'
import { applyGenPresetByName, applyVictimPreset, useDatasets, useGenPresets, useVictimPresets } from './api'
import { capture, runGeneration } from './store'

export const DATA_TABS = [
  { value: 'studio', label: 'Studio' },
  { value: 'generate', label: 'Generate' },
  { value: 'explore', label: 'Explore' },
] as const
export type Tab = (typeof DATA_TABS)[number]['value']

export const isTab = (t: string | undefined): t is Tab => DATA_TABS.some((x) => x.value === t)

/** Palette commands (group "Data"), mounted once in the shell; `N` captures while the Data section is open. */
export function DataCommands(): null {
  useEffect(() => {
    const section = { hotkeyScope: 'section:data' } as const
    const nav = (id: string, title: string, tab: Tab, icon: React.ReactNode): Command => ({ id, title, group: 'Data', icon, run: () => navigate(`/data/${tab}`) })
    return registerCommands([
      { id: 'data.capture', title: 'Capture victim view', group: 'Data', icon: <Camera />, hotkey: 'N', ...section, run: () => void capture() },
      nav('data.studio', 'Go to Victim Studio', 'studio', <FlaskConical />),
      nav('data.generate', 'Go to Generate dataset', 'generate', <Database />),
      nav('data.explore', 'Go to Explore datasets', 'explore', <Search />),
      {
        id: 'data.explore.open',
        title: 'Open dataset…',
        group: 'Data',
        icon: <FolderOpen />,
        keywords: ['explore', 'browse', 'dataset'],
        run: () => {
          navigate('/data/explore')
          setTimeout(() => document.querySelector<HTMLElement>('[aria-label="Dataset"]')?.click(), 120)
        },
      },
      { id: 'data.generate.start', title: 'Generate dataset with current settings', group: 'Data', icon: <Play />, run: () => void runGeneration() },
    ])
  }, [])

  const { data: datasets = [] } = useDatasets()
  const dsKey = datasets.map((d) => d.name).join('\u0000')
  useEffect(() => {
    const offs = datasets.map((d) =>
      registerCommand({
        id: `data.explore.open.${d.name}`,
        title: `Open dataset: ${d.name}`,
        group: 'Data',
        icon: <FolderOpen />,
        keywords: ['explore', 'browse', 'dataset'],
        run: () => {
          useExplore.getState().setDataset(d.name)
          navigate(`/data/explore?dataset=${encodeURIComponent(d.name)}`)
        },
      }),
    )
    return () => offs.forEach((o) => o())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dsKey])

  const { data: victimPresets = [] } = useVictimPresets()
  const { data: genPresets = [] } = useGenPresets()
  const key = victimPresets.join('\u0000') + '|' + genPresets.map((p) => p.name).join('\u0000')
  useEffect(() => {
    const offs = [
      ...victimPresets.map((n) =>
        registerCommand({ id: `data.preset.victim.${n}`, title: `Apply studio preset: ${n}`, group: 'Data', keywords: ['preset', 'victim', 'studio'], run: () => void applyVictimPreset(n) }),
      ),
      ...genPresets.map((p) =>
        registerCommand({ id: `data.preset.gen.${p.name}`, title: `Apply generation preset: ${p.name}`, group: 'Data', keywords: ['preset', 'generate', 'dataset'], run: () => void applyGenPresetByName(p.name) }),
      ),
    ]
    return () => offs.forEach((o) => o())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return null
}
