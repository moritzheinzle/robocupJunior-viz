import { Command } from 'cmdk'
import { Search } from 'lucide-react'
import type { ReactNode } from 'react'
import { KeyHint } from './KeyHint'
import s from './CommandPalette.module.css'

export interface PaletteItem {
  id: string
  title: string
  /** Extra words that should match the search. */
  keywords?: string[]
  icon?: ReactNode
  /** Key combo to show on the right, e.g. ['Ctrl', 'K']. */
  keys?: string[]
  onSelect: () => void
}

export interface PaletteGroup {
  heading: string
  items: PaletteItem[]
}

export interface CommandPaletteProps {
  open: boolean
  onOpenChange: (o: boolean) => void
  groups: PaletteGroup[]
  placeholder?: string
}

/** cmdk-based palette. Purely presentational: the app feeds it groups (see lib/commands). */
export function CommandPalette({ open, onOpenChange, groups, placeholder = 'Type a command…' }: CommandPaletteProps) {
  return (
    <Command.Dialog
      open={open}
      onOpenChange={onOpenChange}
      label="Command palette"
      overlayClassName={s.overlay}
      contentClassName={s.content}
    >
      <div className={s.inputRow}>
        <Search size={14} className={s.searchIcon} />
        <Command.Input className={s.input} placeholder={placeholder} autoFocus />
      </div>
      <Command.List className={s.list}>
        <Command.Empty className={s.empty}>No matching commands</Command.Empty>
        {groups.map((g) => (
          <Command.Group key={g.heading} heading={g.heading} className={s.group}>
            {g.items.map((it) => (
              <Command.Item
                key={it.id}
                value={`${g.heading} ${it.title}`}
                keywords={it.keywords}
                onSelect={it.onSelect}
                className={s.item}
              >
                <span className={s.icon}>{it.icon}</span>
                <span className={s.title}>{it.title}</span>
                {it.keys && <KeyHint keys={it.keys} />}
              </Command.Item>
            ))}
          </Command.Group>
        ))}
      </Command.List>
    </Command.Dialog>
  )
}
