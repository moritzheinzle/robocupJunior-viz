import { Redirect, useRoute } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Tabs } from '../../ds'
import { TesterTab } from './Tester'
import { TrainTab } from './Train'
import { WizardTab } from './Wizard'
import s from './Train.module.css'
import { TRAIN_TABS, isTab } from './commands'
export { TrainCommands } from './commands'




export function TrainScreen() {
  const [, params] = useRoute<{ tab?: string }>('/train/:tab')
  const tab = params?.tab
  if (!isTab(tab)) return <Redirect to="/train/train" replace />
  return (
    <div className={s.screen}>
      <Tabs value={tab} onChange={(v) => navigate(`/train/${v}`)} items={TRAIN_TABS.map((t) => ({ value: t.value, label: t.label }))} className={s.tabs} />
      <div className={s.tabBody}>{tab === 'train' ? <TrainTab /> : tab === 'wizard' ? <WizardTab /> : <TesterTab />}</div>
    </div>
  )
}
