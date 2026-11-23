import { Redirect, useRoute } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Tabs } from '../../ds'
import { Explore } from './explore/Explore'
import { Generate } from './Generate'
import { Studio } from './Studio'
import s from './Data.module.css'
import { DATA_TABS, isTab } from './commands'
export { DataCommands } from './commands'



export function Data() {
  const [, params] = useRoute<{ tab?: string }>('/data/:tab')
  const tab = params?.tab
  if (!isTab(tab)) return <Redirect to="/data/studio" replace />
  return (
    <div className={s.data}>
      <Tabs value={tab} onChange={(v) => navigate(`/data/${v}`)} items={DATA_TABS.map((t) => ({ value: t.value, label: t.label }))} className={s.tabs} />
      <div className={s.tabBody}>
        {tab === 'studio' && <Studio />}
        {tab === 'generate' && <Generate />}
        {tab === 'explore' && <Explore />}
      </div>
    </div>
  )
}
