import type { components } from '../../api/client'

export type RunItem = components['schemas']['RunListItem']
export type RunPage = components['schemas']['RunPage']
export type RunDetail = components['schemas']['RunDetail']
export type RunRef = components['schemas']['RunRef']
export type ArtifactInfo = components['schemas']['ArtifactInfo']
export type CompareResult = components['schemas']['CompareResult']
export type ConfigDiffEntry = components['schemas']['ConfigDiffEntry']
export type RunStatus = RunItem['status']

export const MAX_COMPARE = 4
export const STATUSES: RunStatus[] = ['running', 'succeeded', 'failed', 'cancelled']

// -- list filters in the URL ---------------------------------------------------------------------------------------

export interface RunFilters {
  kind: string
  status: string
  tag: string
  q: string
}

export const NO_FILTERS: RunFilters = { kind: '', status: '', tag: '', q: '' }

export function parseFilters(search: string): RunFilters {
  const p = new URLSearchParams(search)
  const get = (k: keyof RunFilters) => p.get(k) ?? ''
  const status = get('status')
  return { kind: get('kind'), status: (STATUSES as string[]).includes(status) ? status : '', tag: get('tag'), q: get('q') }
}

export function filtersToSearch(f: RunFilters): string {
  const p = new URLSearchParams()
  for (const k of ['kind', 'status', 'tag', 'q'] as const) if (f[k]) p.set(k, f[k])
  const s = p.toString()
  return s ? `?${s}` : ''
}

export const filtersActive = (f: RunFilters): boolean => !!(f.kind || f.status || f.tag || f.q.trim())

/** Query params of `GET /api/runs/page` (empty filters are left out). */
export function pageQuery(f: RunFilters, cursor: string | null, limit = 60) {
  return { limit, ...(f.kind && { kind: f.kind }), ...(f.status && { status: f.status }), ...(f.tag && { tag: f.tag }), ...(f.q.trim() && { q: f.q.trim() }), ...(cursor && { cursor }) }
}

// -- paging -------------------------------------------------------------------------------------------------------

/** The server order: newest first, ties by id (a total order, which is what makes the cursor stable). */
export const newerFirst = (a: Pick<RunItem, 'created' | 'id'>, b: Pick<RunItem, 'created' | 'id'>): number => b.created - a.created || (a.id < b.id ? 1 : a.id > b.id ? -1 : 0)

/** Flatten the loaded pages: drop duplicates (pages shift while runs arrive; the first copy is the freshest) and keep the order. */
export function mergePages(pages: RunPage[]): RunItem[] {
  const seen = new Set<string>()
  const out: RunItem[] = []
  for (const p of pages)
    for (const r of p.items)
      if (!seen.has(r.id)) {
        seen.add(r.id)
        out.push(r)
      }
  return out.sort(newerFirst)
}

export interface Anchor {
  created: number
  id: string
}

/**
 * Hold back runs newer than `anchor` (the newest run the user has seen) so rows do not jump under a scrolled list.
 * With no anchor everything is shown.
 */
export function splitNew(items: RunItem[], anchor: Anchor | null): { shown: RunItem[]; fresh: number } {
  if (!anchor) return { shown: items, fresh: 0 }
  const shown = items.filter((r) => newerFirst(r, anchor) >= 0)
  return { shown, fresh: items.length - shown.length }
}

// -- selection and compare URL ------------------------------------------------------------------------------------

export function toggleSelected(sel: string[], id: string): { selected: string[]; rejected: boolean } {
  if (sel.includes(id)) return { selected: sel.filter((x) => x !== id), rejected: false }
  if (sel.length >= MAX_COMPARE) return { selected: sel, rejected: true }
  return { selected: [...sel, id], rejected: false }
}

export interface CompareParams {
  ids: string[]
  event: string
  x: string
  all: boolean
}

export function parseCompare(search: string): CompareParams {
  const p = new URLSearchParams(search)
  const ids = [...new Set((p.get('ids') ?? '').split(',').map((s) => s.trim()).filter(Boolean))].slice(0, MAX_COMPARE)
  return { ids, event: p.get('event') ?? '', x: p.get('x') ?? '', all: p.get('diff') === 'all' }
}

export function compareHref(c: Partial<CompareParams> & { ids: string[] }): string {
  const p = new URLSearchParams()
  p.set('ids', c.ids.join(','))
  if (c.event) p.set('event', c.event)
  if (c.x) p.set('x', c.x)
  if (c.all) p.set('diff', 'all')
  return `/runs/compare?${p.toString().replaceAll('%2C', ',')}`
}

// -- formatting ----------------------------------------------------------------------------------------------------

export function formatWhen(epochSeconds: number | null | undefined): string {
  if (epochSeconds == null) return '–'
  const d = new Date(epochSeconds * 1000)
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

export function formatScalar(v: unknown): string {
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(+v.toPrecision(4))
  if (typeof v === 'string') return v
  if (v === null || v === undefined) return '–'
  return JSON.stringify(v)
}

/** Up to `n` scalar summary entries as "key value" pairs for the table row. */
export function summaryDigest(summary: Record<string, unknown>, n = 2): { key: string; value: string }[] {
  return Object.entries(summary)
    .filter(([, v]) => typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean')
    .slice(0, n)
    .map(([key, v]) => ({ key, value: formatScalar(v) }))
}

/** Nested objects to dotted paths (lists and scalars are leaves), like the server's config diff. */
export function flatten(obj: unknown, prefix = ''): [string, unknown][] {
  if (obj && typeof obj === 'object' && !Array.isArray(obj) && Object.keys(obj).length) {
    return Object.entries(obj).flatMap(([k, v]) => flatten(v, prefix ? `${prefix}.${k}` : k))
  }
  return prefix ? [[prefix, obj]] : []
}

// -- API errors and delete flow -----------------------------------------------------------------------------------

/** A readable message for a FastAPI error body: 422 lists, `{message}` objects and plain strings. */
export function formatApiError(err: unknown, fallback = 'Request failed'): string {
  const detail = (err as { detail?: unknown } | null)?.detail ?? err
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    const msgs = detail.map((d) => {
      const e = d as { loc?: unknown[]; msg?: string }
      const where = (e.loc ?? []).filter((l) => l !== 'body').join('.')
      return where ? `${where}: ${e.msg ?? ''}` : (e.msg ?? '')
    })
    return msgs.filter(Boolean).join('; ') || fallback
  }
  if (detail && typeof detail === 'object' && typeof (detail as { message?: unknown }).message === 'string') return (detail as { message: string }).message
  return fallback
}

export type DeleteOutcome =
  | { kind: 'deleted' }
  | { kind: 'gone' }
  | { kind: 'dependents'; ids: string[] }
  | { kind: 'running' }
  | { kind: 'error'; message: string }

/** Sort a DELETE response into what the dialog does next. 404 means somebody else already deleted it. */
export function classifyDelete(status: number, body: unknown, force: boolean): DeleteOutcome {
  if (status >= 200 && status < 300) return { kind: 'deleted' }
  if (status === 404) return { kind: 'gone' }
  if (status === 409) {
    const detail = (body as { detail?: unknown } | null)?.detail
    const deps = (detail as { dependents?: unknown } | undefined)?.dependents
    if (Array.isArray(deps) && !force) return { kind: 'dependents', ids: deps.map(String) }
    if (typeof detail === 'string' && /running/i.test(detail)) return { kind: 'running' }
    return { kind: 'error', message: formatApiError(body, 'Conflict') }
  }
  return { kind: 'error', message: formatApiError(body) }
}

// -- artifacts ----------------------------------------------------------------------------------------------------

export const PREVIEW_TEXT_MAX = 256 * 1024
export const PREVIEW_IMAGE_MAX = 8 * 1024 * 1024

export type PreviewKind = 'json' | 'text' | 'image'

/** What can be shown inline. HTML and SVG never are: the server sends them as downloads and the UI never renders them as markup. */
export function previewKind(a: Pick<ArtifactInfo, 'name' | 'size' | 'media_type'>): PreviewKind | null {
  const t = a.media_type.toLowerCase()
  const name = a.name.toLowerCase()
  if (t === 'image/png' || t === 'image/jpeg' || t === 'image/webp' || t === 'image/gif') return a.size <= PREVIEW_IMAGE_MAX ? 'image' : null
  if (a.size > PREVIEW_TEXT_MAX) return null
  if (t === 'application/json') return 'json'
  if (t === 'application/x-ndjson' || t === 'text/plain' || t === 'text/csv' || name.endsWith('.log') || name.endsWith('.txt')) return 'text'
  return null
}

export const artifactUrl = (runId: string, name: string): string => `/api/runs/${encodeURIComponent(runId)}/artifacts/${name.split('/').map(encodeURIComponent).join('/')}`

/** Pretty JSON when it parses, else the text as is. Always returned as a plain string. */
export function formatPreview(kind: PreviewKind, text: string): string {
  if (kind !== 'json') return text
  try {
    return JSON.stringify(JSON.parse(text), null, 2)
  } catch {
    return text
  }
}
