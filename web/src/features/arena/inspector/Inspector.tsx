import { Tabs } from '../../../ds'
import { useArena, type InspectorTab } from '../arenaStore'
import { DriveTab } from './DriveTab'
import { LensTab } from './LensTab'
import { LightsTab } from './LightsTab'
import { SceneTab } from './SceneTab'
import s from './Inspector.module.css'

const TABS: { value: InspectorTab; label: string }[] = [
  { value: 'drive', label: 'Drive' },
  { value: 'scene', label: 'Scene' },
  { value: 'lights', label: 'Lights' },
  { value: 'lens', label: 'Lens' },
]

/** Right-hand inspector (320 px, toggled with `]`). */
export function Inspector() {
  const tab = useArena((a) => a.tab)
  const setTab = useArena((a) => a.setTab)
  return (
    <aside className={s.inspector} data-testid="inspector" aria-label="Inspector">
      <Tabs value={tab} onChange={(v) => setTab(v as InspectorTab)} items={TABS} className={s.tabs} />
      <div className={s.scroll}>
        {tab === 'drive' && <DriveTab />}
        {tab === 'scene' && <SceneTab />}
        {tab === 'lights' && <LightsTab />}
        {tab === 'lens' && <LensTab />}
      </div>
    </aside>
  )
}
