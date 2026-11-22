/** Selection model of the Explore grid. Positions are indices into the filtered list. Everything is pure. */

export interface Selection {
  set: ReadonlySet<number>
  /** Origin of a shift-range. */
  anchor: number | null
  /** The keyboard focus cell. */
  focus: number | null
}

export const emptySelection: Selection = { set: new Set(), anchor: null, focus: null }

export interface Mods {
  shift?: boolean
  /** Ctrl or Cmd. */
  mod?: boolean
}

export function range(a: number, b: number): number[] {
  const lo = Math.min(a, b)
  const hi = Math.max(a, b)
  const out: number[] = []
  for (let i = lo; i <= hi; i++) out.push(i)
  return out
}

/** Click on `pos`: plain replaces, Ctrl/Cmd toggles, Shift selects the range from the anchor (Ctrl+Shift adds it). */
export function clickSelect(sel: Selection, pos: number, { shift, mod }: Mods = {}): Selection {
  if (shift && sel.anchor != null) {
    const r = range(sel.anchor, pos)
    return { set: new Set(mod ? [...sel.set, ...r] : r), anchor: sel.anchor, focus: pos }
  }
  if (mod) {
    const set = new Set(sel.set)
    if (!set.delete(pos)) set.add(pos)
    return { set, anchor: pos, focus: pos }
  }
  return { set: new Set([pos]), anchor: pos, focus: pos }
}

/** Space: toggle the focus cell, keeping the rest. */
export function toggleSelect(sel: Selection, pos: number): Selection {
  return clickSelect(sel, pos, { mod: true })
}

/** Arrow keys: move the focus; with Shift the selection becomes the range from the anchor to the new focus. */
export function moveSelect(sel: Selection, to: number, shift: boolean): Selection {
  if (!shift) return { ...sel, focus: to }
  const anchor = sel.anchor ?? sel.focus ?? to
  return { set: new Set(range(anchor, to)), anchor, focus: to }
}

export function selectAll(total: number): Selection {
  if (total <= 0) return emptySelection
  return { set: new Set(range(0, total - 1)), anchor: 0, focus: 0 }
}

/** Box select: replaces the selection with `hit`, or adds to `base` when additive (Ctrl/Shift held at drag start). */
export function boxSelect(base: ReadonlySet<number>, hit: readonly number[], additive: boolean): Selection {
  const set = new Set(additive ? base : [])
  for (const p of hit) set.add(p)
  return { set, anchor: hit.length ? hit[0] : null, focus: hit.length ? hit[hit.length - 1] : null }
}

/** Drop positions beyond a shrunken list. */
export function clampSelection(sel: Selection, total: number): Selection {
  if (sel.set.size === 0 && sel.focus == null) return sel
  const set = new Set([...sel.set].filter((p) => p < total))
  const clamp = (p: number | null) => (p == null || total === 0 ? null : Math.min(p, total - 1))
  return { set, anchor: clamp(sel.anchor), focus: clamp(sel.focus) }
}

/** Sorted array of the selected positions. */
export const selectedList = (sel: Selection): number[] => [...sel.set].sort((a, b) => a - b)
