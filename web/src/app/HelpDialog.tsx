import { useSyncExternalStore } from 'react'
import { Dialog, KeyHint } from '../ds'
import { formatCombo, hotkeysVersion, listHotkeys, subscribeHotkeys, useScope, type Hotkey } from '../lib/hotkeys'
import { useUi } from './uiStore'
import s from './HelpDialog.module.css'

const scopeLabel = (h: Hotkey): string =>
  h.scope === 'global' ? 'Global' : h.scope === 'viewport' ? 'Viewport' : h.scope === 'dialog' ? 'Dialogs' : `${h.scope.slice(8)} section`

/** `?` cheat sheet: every registered hotkey, grouped by scope. */
export function HelpDialog() {
  const open = useUi((u) => u.helpOpen)
  const setOpen = useUi((u) => u.setHelpOpen)
  useScope('dialog', open)
  useSyncExternalStore(subscribeHotkeys, hotkeysVersion, hotkeysVersion)
  const groups = new Map<string, Hotkey[]>()
  if (open) {
    for (const h of listHotkeys()) {
      const k = scopeLabel(h)
      groups.set(k, [...(groups.get(k) ?? []), h])
    }
  }
  return (
    <Dialog open={open} onOpenChange={setOpen} title="Keyboard shortcuts" width={460}>
      <div className={s.body}>
        {[...groups.entries()].map(([label, items]) => (
          <section key={label}>
            <h3 className={s.heading}>{label}</h3>
            <ul className={s.list}>
              {items.map((h) => (
                <li key={h.id} className={s.row}>
                  <span>{h.description}</span>
                  <span className={s.keys}>
                    {(Array.isArray(h.combo) ? h.combo : [h.combo]).map((c) => (
                      <KeyHint key={c} keys={formatCombo(c)} />
                    ))}
                  </span>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </Dialog>
  )
}
