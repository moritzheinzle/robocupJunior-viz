import { CheckSquare, Maximize2, Tag, Trash2, XSquare } from 'lucide-react'
import { useEffect } from 'react'
import { registerCommand } from '../../../lib/commands'
import { isEditableTarget, registerHotkey } from '../../../lib/hotkeys'
import { deleteSelection, relabelSelection } from './actions'
import { classForDigit, classOrder, MAX_CLASS_KEYS } from './keymap'
import { moveFocusPos } from './gridMath'
import { emptySelection, moveSelect, selectAll, toggleSelect } from './selection'
import { useExplore } from './store'

const st = useExplore.getState

/** True while a popup (select list, menu) is open: its own arrow/enter handling must win. */
const overlayOpen = (): boolean => document.querySelector('[role="listbox"],[role="menu"],[role="dialog"]') != null

const free = (): boolean => !isEditableTarget(document.activeElement) && !overlayOpen() && !st().busy

/** Space/Enter would also click a focused button: only act when focus is on the grid or nowhere. */
const gridActive = (): boolean => {
  const a = document.activeElement
  return free() && (!a || a === document.body || (a as HTMLElement).dataset?.testid === 'explore-grid')
}

function move(dx: number, dy: number, shift: boolean): void {
  const { sel, cols, total } = st()
  const to = moveFocusPos({ cols, total }, sel.focus, dx, dy)
  if (to >= 0) st().setSel(moveSelect(sel, to, shift))
}

export function selectAllInFilter(): void {
  st().setSel(selectAll(st().total))
}

export function clearSelection(): void {
  if (st().sel.set.size) st().setSel({ ...emptySelection, focus: st().sel.focus })
}

export function openLarge(pos: number | null = st().sel.focus): void {
  if (pos != null && pos >= 0 && pos < st().total) st().setDetail(pos)
}

const hasSel = (): boolean => st().sel.set.size > 0

/** Explore keyboard: arrows move the focus, Space toggles, Enter opens the large view, digits relabel, Del deletes, Esc clears. */
export function useExploreHotkeys(): void {
  useEffect(() => {
    const scope = 'section:data' as const
    const hk = (id: string, combo: string | string[], description: string, run: (e: KeyboardEvent) => void, when: () => boolean = free) =>
      registerHotkey({ id: `explore.${id}`, combo, scope, description, run, when })
    const digits = Array.from({ length: MAX_CLASS_KEYS }, (_, i) => i + 1).map((d) =>
      hk(
        `class.${d}`,
        String(d),
        `Relabel selection to class ${d}`,
        () => {
          const label = classForDigit(classOrder(st().info?.classes), d)
          if (label) relabelSelection(label)
        },
        () => free() && hasSel() && classForDigit(classOrder(st().info?.classes), d) != null,
      ),
    )
    const offs = [
      ...digits,
      hk('delete', ['Delete', 'Backspace'], 'Delete the selected samples', () => deleteSelection(), () => free() && hasSel()),
      hk('clear', 'Escape', 'Clear the selection', () => clearSelection(), () => free() && hasSel()),
      hk('all', 'Mod+A', 'Select all samples in the filter', () => selectAllInFilter(), () => !isEditableTarget(document.activeElement) && !overlayOpen()),
      hk('left', 'ArrowLeft', 'Move focus left', (e) => move(-1, 0, e.shiftKey)),
      hk('right', 'ArrowRight', 'Move focus right', (e) => move(1, 0, e.shiftKey)),
      hk('up', 'ArrowUp', 'Move focus up', (e) => move(0, -1, e.shiftKey)),
      hk('down', 'ArrowDown', 'Move focus down', (e) => move(0, 1, e.shiftKey)),
      hk('home', 'Home', 'Focus the first sample', (e) => st().total && st().setSel(moveSelect(st().sel, 0, e.shiftKey))),
      hk('end', 'End', 'Focus the last sample', (e) => st().total && st().setSel(moveSelect(st().sel, st().total - 1, e.shiftKey))),
      hk('toggle', 'Space', 'Toggle the focused sample', () => st().sel.focus != null && st().setSel(toggleSelect(st().sel, st().sel.focus!)), gridActive),
      hk('open', 'Enter', 'Open the large view', () => openLarge(), () => gridActive() && st().sel.focus != null),
    ]
    return () => offs.forEach((o) => o())
  }, [])
}

/** Palette commands (group "Data") for the open dataset. The relabel commands follow the dataset's classes. */
export function useExploreCommands(classKey: string): void {
  useEffect(() => {
    const g = 'Data'
    const order = classKey ? classKey.split('\u0000') : []
    const offs = [
      registerCommand({ id: 'data.explore.selectAll', title: 'Select all samples in filter', group: g, icon: <CheckSquare />, keywords: ['explore'], run: selectAllInFilter }),
      registerCommand({ id: 'data.explore.clear', title: 'Clear selection', group: g, icon: <XSquare />, keywords: ['explore', 'deselect'], when: hasSel, run: clearSelection }),
      registerCommand({ id: 'data.explore.delete', title: 'Delete selection', group: g, icon: <Trash2 />, keywords: ['explore', 'remove'], when: hasSel, run: deleteSelection }),
      registerCommand({ id: 'data.explore.large', title: 'Open focused sample in large view', group: g, icon: <Maximize2 />, keywords: ['explore', 'inspect'], when: () => st().sel.focus != null, run: () => openLarge() }),
      ...order.map((label) =>
        registerCommand({
          id: `data.explore.relabel.${label}`,
          title: `Relabel selection to ${label}`,
          group: g,
          icon: <Tag />,
          keywords: ['explore', 'class', 'label'],
          when: hasSel,
          run: () => relabelSelection(label),
        }),
      ),
    ]
    return () => offs.forEach((o) => o())
  }, [classKey])
}
