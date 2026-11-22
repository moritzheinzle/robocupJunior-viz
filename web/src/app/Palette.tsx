import { useMemo } from 'react'
import { CommandPalette } from '../ds'
import { groupCommands, useCommands } from '../lib/commands'
import { formatCombo, useScope } from '../lib/hotkeys'
import { useUi } from './uiStore'

/** The Mod+K palette, fed by the command registry. */
export function Palette() {
  const open = useUi((u) => u.paletteOpen)
  const setOpen = useUi((u) => u.setPaletteOpen)
  const commands = useCommands()
  useScope('dialog', open)
  const groups = useMemo(
    () =>
      open
        ? groupCommands(commands).map((g) => ({
            heading: g.heading,
            items: g.items.map((c) => ({
              id: c.id,
              title: c.title,
              icon: c.icon,
              keywords: c.keywords,
              keys: c.hotkey ? formatCombo(Array.isArray(c.hotkey) ? c.hotkey[0] : c.hotkey) : undefined,
              onSelect: () => {
                setOpen(false)
                c.run()
              },
            })),
          }))
        : [],
    [commands, open, setOpen],
  )
  return <CommandPalette open={open} onOpenChange={setOpen} groups={groups} />
}
