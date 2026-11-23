import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { create } from 'zustand'

type SlotName = 'actions' | 'status'

interface SlotStore {
  els: Record<SlotName, HTMLElement | null>
  set: (name: SlotName, el: HTMLElement | null) => void
}

export const useSlots = create<SlotStore>((set) => ({
  els: { actions: null, status: null },
  set: (name, el) => set((s) => ({ els: { ...s.els, [name]: el } })),
}))

/** Shell side: ref callback for the slot container. */
export const slotRef = (name: SlotName) => (el: HTMLElement | null) => useSlots.getState().set(name, el)

function Slot({ name, children }: { name: SlotName; children: ReactNode }) {
  const el = useSlots((s) => s.els[name])
  return el ? createPortal(children, el) : null
}

/** Section screens render their header actions (segmented controls, buttons) through this. */
export const HeaderActions = ({ children }: { children: ReactNode }) => <Slot name="actions">{children}</Slot>

/** Section screens render their status-bar text (e.g. "Coverage 42%") through this. */
export const StatusSlot = ({ children }: { children: ReactNode }) => <Slot name="status">{children}</Slot>
