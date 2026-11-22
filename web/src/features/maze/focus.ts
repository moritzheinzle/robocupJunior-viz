/** Validation helpers: group issues, and pan/zoom the view to an issue's tile. */
import { MAX_SCALE, MIN_SCALE, type View } from '../arena/map/draw'
import type { IssueDto } from './types'

export interface Focus {
  view: View
  level: number
  col: number
  row: number
}

/** Centre tile (col,row) in a w x h canvas, zooming in to at least `minScale` px per tile (never zooming out). */
export function focusTile(view: View, size: { w: number; h: number }, col: number, row: number, minScale = 64): View {
  const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, Math.max(view.scale, minScale)))
  return { scale, ox: size.w / 2 - (col + 0.5) * scale, oy: size.h / 2 - (row + 0.5) * scale }
}

export function focusIssue(view: View, size: { w: number; h: number }, issue: Pick<IssueDto, 'level' | 'col' | 'row'>): Focus {
  return { view: focusTile(view, size, issue.col, issue.row), level: issue.level, col: issue.col, row: issue.row }
}

export interface IssueGroups {
  errors: IssueDto[]
  warnings: IssueDto[]
}

export function groupIssues(issues: IssueDto[]): IssueGroups {
  return { errors: issues.filter((i) => i.severity === 'error'), warnings: issues.filter((i) => i.severity !== 'error') }
}

/** Stable identity of an issue (the list is re-fetched after every edit). */
export const issueKey = (i: IssueDto): string => `${i.code}|${i.level}|${i.col}|${i.row}|${i.side ?? ''}`

/** Issues of one level, strongest severity per tile, for the canvas markers. */
export function markersForLevel(issues: IssueDto[], level: number): Map<string, 'error' | 'warning'> {
  const m = new Map<string, 'error' | 'warning'>()
  for (const i of issues) {
    if (i.level !== level) continue
    const k = `${i.col},${i.row}`
    if (m.get(k) !== 'error') m.set(k, i.severity === 'error' ? 'error' : 'warning')
  }
  return m
}
