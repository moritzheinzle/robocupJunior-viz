/** Class keys: digits 1-9 assign the Nth class (alphabetical, so the mapping does not jump when counts change). */

export const MAX_CLASS_KEYS = 9

export function classOrder(counts: Record<string, number> | undefined): string[] {
  return Object.keys(counts ?? {}).sort((a, b) => a.localeCompare(b))
}

/** Class bound to digit `digit` (1-9), or null. */
export function classForDigit(order: readonly string[], digit: number): string | null {
  if (!Number.isInteger(digit) || digit < 1 || digit > MAX_CLASS_KEYS) return null
  return order[digit - 1] ?? null
}

/** Digit bound to a class, or null (beyond the 9th class, or unknown). */
export function digitForClass(order: readonly string[], label: string): number | null {
  const i = order.indexOf(label)
  return i >= 0 && i < MAX_CLASS_KEYS ? i + 1 : null
}

/** Deletes above this many samples need a confirm dialog (a delete cannot be undone). */
export const DELETE_CONFIRM_ABOVE = 20
