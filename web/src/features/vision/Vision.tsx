import { useEffect } from 'react'
import { Redirect, useRoute } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Spinner, SplitPane } from '../../ds'
import { useUi } from '../../app/uiStore'
import { StatusSlot } from '../../app/slots'
import { queryClient } from '../../api/queryClient'
import { useTopic } from '../../ws/topics'
import { activateTab, fetchTab, tabsQuery, useEditor, useTabs } from './api'
import { AddNodeDialog } from './AddNodeDialog'
import { Canvas } from './Canvas'
import { Inspector } from './Inspector'
import { useVisionMeta } from './meta'
import { PresetsDialog } from './PresetsDialog'
import { Previews } from './Previews'
import { TabsBar } from './TabsBar'
import { Toolbar } from './Toolbar'
import { EvolveScreen, ModeSwitch } from './evolve/EvolveScreen'
import { EvolveFollower } from './evolve/follow'
import { useEvolveUi } from './evolve/store'
import type { components } from '../../api/schema'
import s from './Vision.module.css'

export { VisionCommands } from './commands'

type TabList = components['schemas']['TabList']

const STATUS: Record<string, string> = { idle: '', pending: 'Unsaved', saving: 'Saving…', saved: 'Saved', error: 'Not saved' }

let openToken = 0

/** Make `id` the edited tab: commit the previous tab's edits, fetch the server's version, adopt it. */
async function openTab(id: string): Promise<void> {
  const token = ++openToken
  await useEditor.getState().flush()
  // activating bumps the tab's revision, so do it before reading the revision we edit against
  const cached = queryClient.getQueryData<TabList>(tabsQuery.queryKey)
  if (cached?.active !== id) await activateTab(id)
  if (token !== openToken) return
  const r = await fetchTab(id)
  if (token !== openToken) return
  if (!r.ok) {
    const list = await queryClient.fetchQuery({ ...tabsQuery, staleTime: 0 }).catch(() => null)
    if (token === openToken && list?.tabs[0]) navigate(`/vision/${list.active || list.tabs[0].id}`, { replace: true })
    return
  }
  useVisionMeta.getState().set(null)
  useEditor.getState().open(r.data)
}

function Status() {
  const status = useEditor((e) => e.status)
  const nodes = useEditor((e) => e.graph.nodes.length)
  const links = useEditor((e) => e.graph.links.length)
  return (
    <>
      <span className="tnum" data-testid="vision-counts">
        {nodes} nodes, {links} links
      </span>
      <span data-testid="vision-save-status" data-status={status}>
        {STATUS[status]}
      </span>
    </>
  )
}

export function Vision() {
  const [, params] = useRoute<{ tabId?: string }>('/vision/:tabId')
  const wanted = params?.tabId
  const { data: list } = useTabs()
  const live = useTopic<TabList>('vision.tabs')
  const inspector = useUi((u) => u.rightPanel)
  const loaded = useEditor((e) => e.tabId)
  const evolve = useEvolveUi((u) => u.open)

  useEffect(() => {
    if (live) queryClient.setQueryData(tabsQuery.queryKey, live)
  }, [live])

  useEffect(() => {
    if (!wanted) return
    void openTab(wanted)
    return () => {
      openToken++
      void useEditor.getState().flush().then(() => {
        // leaving the section (not switching tabs): drop the session once everything is committed
        if (!location.pathname.startsWith('/vision')) useEditor.getState().close()
      })
    }
  }, [wanted])

  // commit pending edits when the page is hidden or closed
  useEffect(() => {
    const flush = () => void useEditor.getState().flush()
    const onVis = () => document.visibilityState === 'hidden' && flush()
    document.addEventListener('visibilitychange', onVis)
    window.addEventListener('pagehide', flush)
    return () => {
      document.removeEventListener('visibilitychange', onVis)
      window.removeEventListener('pagehide', flush)
    }
  }, [])

  if (!wanted) return list ? <Redirect to={`/vision/${list.active || list.tabs[0]?.id}`} replace /> : <Spinner />
  const ready = loaded === wanted

  return (
    <div className={s.vision} data-testid="vision">
      <StatusSlot>
        <Status />
      </StatusSlot>
      <TabsBar activeId={wanted} />
      {evolve ? (
        <>
          <div className={s.toolbar} data-testid="vision-toolbar">
            <ModeSwitch />
          </div>
          <EvolveScreen />
        </>
      ) : (
        <>
          <Toolbar />
          <div className={s.body}>
            <SplitPane fixed="second" defaultSize={340} min={260} max={620} collapsed={!inspector} storageKey="vision.side" className={s.split}>
              <div className={s.canvasCol}>{ready ? <Canvas tabId={wanted} /> : <div className={s.loading}><Spinner /></div>}</div>
              <aside className={s.side}>
                <Previews />
                <Inspector />
              </aside>
            </SplitPane>
          </div>
        </>
      )}
      <EvolveFollower />
      <AddNodeDialog />
      <PresetsDialog />
    </div>
  )
}
