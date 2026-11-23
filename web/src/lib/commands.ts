import { useSyncExternalStore, type ReactNode } from 'react'
import { registerHotkey, type Scope } from './hotkeys'

export interface Command {
  id: string
  title: string
  /** Palette group heading: 'General', 'Navigation' or a section title. */
  group: string
  /** Optional shortcut. It is registered in the hotkey registry too, so palette hint and key always agree. */
  hotkey?: string | string[]
  hotkeyScope?: Scope
  icon?: ReactNode
  keywords?: string[]
  /** Hidden from the palette (and disabled as hotkey) while this returns false. */
  when?: () => boolean
  run: () => void
}

const commands = new Map<string, Command>()
const listeners = new Set<() => void>()
let snapshot: Command[] = []

function changed(): void {
  snapshot = [...commands.values()]
  for (const l of listeners) l()
}

/** Register a command (and its hotkey). Returns the disposer. */
export function registerCommand(cmd: Command): () => void {
  commands.set(cmd.id, cmd)
  const offKey = cmd.hotkey
    ? registerHotkey({
        id: cmd.id,
        combo: cmd.hotkey,
        scope: cmd.hotkeyScope ?? 'global',
        description: cmd.title,
        when: cmd.when,
        run: () => cmd.run(),
      })
    : undefined
  changed()
  return () => {
    if (commands.get(cmd.id) === cmd) commands.delete(cmd.id)
    offKey?.()
    changed()
  }
}

export function registerCommands(cmds: Command[]): () => void {
  const offs = cmds.map(registerCommand)
  return () => offs.forEach((o) => o())
}

export function listCommands(): Command[] {
  return snapshot
}

function subscribe(cb: () => void): () => void {
  listeners.add(cb)
  return () => listeners.delete(cb)
}

/** All registered commands (re-renders when the registry changes). Filter with `isAvailable`. */
export function useCommands(): Command[] {
  return useSyncExternalStore(subscribe, listCommands, listCommands)
}

export const isAvailable = (c: Command): boolean => !c.when || c.when()

/** Group available commands for the palette, preserving registration order of groups, 'General' first. */
export function groupCommands(cmds: Command[]): { heading: string; items: Command[] }[] {
  const groups = new Map<string, Command[]>()
  for (const c of cmds.filter(isAvailable)) {
    if (!groups.has(c.group)) groups.set(c.group, [])
    groups.get(c.group)!.push(c)
  }
  const order = ['General', 'Navigation']
  return [...groups.entries()]
    .sort(([a], [b]) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99))
    .map(([heading, items]) => ({ heading, items }))
}
