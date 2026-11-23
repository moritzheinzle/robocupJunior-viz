import { Search } from 'lucide-react'
import { useLocation } from 'wouter'
import { Button, KeyHint } from '../ds'
import { NextStepLink, PipelineChips } from '../features/pipeline/PipelineChips'
import { formatCombo } from '../lib/hotkeys'
import { sectionForPath } from './routes'
import { slotRef } from './slots'
import { useUi } from './uiStore'
import s from './Header.module.css'

export function Header() {
  const [path] = useLocation()
  const section = sectionForPath(path)
  const setPaletteOpen = useUi((u) => u.setPaletteOpen)
  return (
    <header className={s.header}>
      <h1 className={s.title}>{section?.title ?? 'RCJ Maze Sim'}</h1>
      <PipelineChips />
      <div className={s.actions} ref={slotRef('actions')} />
      <NextStepLink />
      <Button size="sm" icon={<Search />} onClick={() => setPaletteOpen(true)} className={s.palette}>
        <span className={s.paletteText}>Search commands</span>
        <KeyHint keys={formatCombo('Mod+K')} />
      </Button>
    </header>
  )
}
