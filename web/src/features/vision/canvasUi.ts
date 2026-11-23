import { create } from 'zustand'

/** Canvas-side UI state that commands need to reach: picker, edge selection and the React Flow actions. */
interface CanvasUi {
  pickerOpen: boolean
  /** Where the next added node goes (flow coordinates); null = centre of the view. */
  pickerAt: [number, number] | null
  edgeSel: number[]
  autoInspect: boolean
  setPicker: (open: boolean, at?: [number, number] | null) => void
  setEdgeSel: (ids: number[]) => void
  setAutoInspect: (on: boolean) => void
}

export const useCanvasUi = create<CanvasUi>((set) => ({
  pickerOpen: false,
  pickerAt: null,
  edgeSel: [],
  autoInspect: true,
  setPicker: (pickerOpen, pickerAt = null) => set({ pickerOpen, pickerAt }),
  setEdgeSel: (edgeSel) => set({ edgeSel }),
  setAutoInspect: (autoInspect) => set({ autoInspect }),
}))

/** Set by the canvas while mounted. */
export const canvasApi: { fit: () => void; center: () => [number, number]; lastPointer: () => [number, number] | null } = {
  fit: () => {},
  center: () => [0, 0],
  lastPointer: () => null,
}
