import { create } from 'zustand'

export interface EvalConfig {
  /** Combo ids; null until the user touched the list (then the server defaults apply). */
  selected: string[] | null
  maxSimS: number
  speed: number
  camHz: number
}

interface EvalUi extends EvalConfig {
  open: boolean
  setOpen: (o: boolean) => void
  toggle: () => void
  setConfig: (c: Partial<EvalConfig>) => void
}

const KEY = 'rcj.arena.eval'
const DEFAULTS: EvalConfig = { selected: null, maxSimS: 120, speed: 0.28, camHz: 12 }

function load(): Partial<EvalUi> {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? '{}') as Partial<EvalUi>
  } catch {
    return {}
  }
}

export const useEvalUi = create<EvalUi>((set, get) => {
  const init = load()
  const persist = () => {
    const { open, selected, maxSimS, speed, camHz } = get()
    try {
      localStorage.setItem(KEY, JSON.stringify({ open, selected, maxSimS, speed, camHz }))
    } catch {
      /* ignore */
    }
  }
  const upd = (p: Partial<EvalUi>) => {
    set(p)
    persist()
  }
  return {
    open: init.open ?? false,
    selected: Array.isArray(init.selected) ? init.selected : DEFAULTS.selected,
    maxSimS: typeof init.maxSimS === 'number' ? init.maxSimS : DEFAULTS.maxSimS,
    speed: typeof init.speed === 'number' ? init.speed : DEFAULTS.speed,
    camHz: typeof init.camHz === 'number' ? init.camHz : DEFAULTS.camHz,
    setOpen: (open) => upd({ open }),
    toggle: () => upd({ open: !get().open }),
    setConfig: (c) => upd(c),
  }
})
