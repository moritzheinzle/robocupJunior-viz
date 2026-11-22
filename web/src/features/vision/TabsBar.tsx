import { Plus, X } from 'lucide-react'
import { useState } from 'react'
import { navigate } from 'wouter/use-browser-location'
import { ConfirmDialog, IconButton, cx } from '../../ds'
import { createTab, deleteTab, refreshTabs, useEditor, useTabs } from './api'
import s from './Vision.module.css'

export async function newTab(opts: { clone_from?: string } = {}): Promise<void> {
  await useEditor.getState().flush()
  const d = await createTab(opts)
  if (d) navigate(`/vision/${d.id}`)
}

/** Closes after the caller confirmed. The server autosaved the tab's graph, but it cannot be reopened from here. */
export async function closeTab(id: string, neighbours: string[]): Promise<void> {
  const i = neighbours.indexOf(id)
  const next = neighbours.filter((t) => t !== id)[Math.max(0, i - 1)]
  if (useEditor.getState().tabId === id) await useEditor.getState().flush()
  if (await deleteTab(id) && next) navigate(`/vision/${next}`)
}

export function TabsBar({ activeId }: { activeId: string }) {
  const { data } = useTabs()
  const tabs = data?.tabs ?? []
  const liveName = useEditor((e) => e.tab?.name)
  const [renaming, setRenaming] = useState<string | null>(null)
  const [closing, setClosing] = useState<{ id: string; name: string } | null>(null)
  const ids = tabs.map((t) => t.id)
  return (
    <div className={s.tabsBar} role="tablist" aria-label="Vision tabs" data-testid="vision-tabs">
      {tabs.map((t) => {
        const active = t.id === activeId
        const name = active && liveName ? liveName : t.name
        return (
          <div key={t.id} className={cx(s.tab, active && s.tabActive)} data-testid={`vision-tab-${t.id}`}>
            {renaming === t.id ? (
              <input
                className={s.tabInput}
                autoFocus
                aria-label="Tab name"
                defaultValue={name}
                maxLength={60}
                onFocus={(e) => e.currentTarget.select()}
                onBlur={(e) => {
                  const v = e.currentTarget.value.trim()
                  setRenaming(null)
                  if (v && v !== name && active) void useEditor.getState().rename(v).then(() => void refreshTabs())
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') e.currentTarget.blur()
                  if (e.key === 'Escape') {
                    e.currentTarget.value = name
                    e.currentTarget.blur()
                  }
                }}
              />
            ) : (
              <button
                type="button"
                role="tab"
                aria-selected={active}
                className={s.tabLabel}
                onClick={() => navigate(`/vision/${t.id}`)}
                onDoubleClick={() => active && setRenaming(t.id)}
                title={active ? 'Double click to rename' : undefined}
              >
                {name}
              </button>
            )}
            {tabs.length > 1 && <IconButton size="sm" className={s.tabClose} label={`Close ${name}`} icon={<X />} onClick={() => setClosing({ id: t.id, name })} />}
          </div>
        )
      })}
      <IconButton size="sm" label="New tab" keys="Shift+N" icon={<Plus />} onClick={() => void newTab()} data-testid="vision-new-tab" />
      <ConfirmDialog
        open={closing != null}
        onOpenChange={(o) => !o && setClosing(null)}
        title={`Close ${closing?.name ?? 'tab'}?`}
        description="The tab and its graph are removed from the workspace. Save it as a preset first if you want to keep it."
        confirmLabel="Close tab"
        destructive
        onConfirm={() => closing && void closeTab(closing.id, ids)}
      />
    </div>
  )
}
