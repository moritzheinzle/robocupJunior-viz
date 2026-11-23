import type { components } from '../../../api/client'
import { ATLAS_COLS, ATLAS_PAGE } from './gridMath'

export type SampleRow = components['schemas']['SampleRow']

/** What a grid query is about: one dataset revision under one filter. Different revs or filters never share cache entries. */
export interface Scope {
  name: string
  rev: string
  /** Class filter (sorted, comma-joined) and the search text. */
  classes: string
  q: string
}

export const scopeKey = (s: Scope): string => `${encodeURIComponent(s.name)}|${s.rev}|${s.classes}|${s.q}`

function filterQuery(s: Scope): string {
  const p = new URLSearchParams()
  if (s.classes) p.set('class', s.classes)
  if (s.q) p.set('q', s.q)
  return p.toString()
}

export const atlasUrl = (s: Scope, page: number, cell: number): string => {
  const base = `offset=${page * ATLAS_PAGE}&limit=${ATLAS_PAGE}&size=${cell}&cols=${ATLAS_COLS}&rev=${encodeURIComponent(s.rev)}`
  const f = filterQuery(s)
  return `/api/datasets/${encodeURIComponent(s.name)}/atlas?${base}${f ? `&${f}` : ''}`
}

export const rowsUrl = (s: Scope, page: number): string => {
  const f = filterQuery(s)
  return `/api/datasets/${encodeURIComponent(s.name)}/samples?offset=${page * ATLAS_PAGE}&limit=${ATLAS_PAGE}${f ? `&${f}` : ''}`
}

export interface AtlasPage {
  bitmap: ImageBitmap
  cols: number
  cell: number
  count: number
}

type Listener = () => void

/**
 * Atlas pages as decoded ImageBitmaps, keyed by (dataset, rev, filter, cell, page).
 * `want()` takes the pages the grid needs in priority order: it starts up to MAX_PARALLEL fetches, aborts requests that
 * are no longer wanted (fast scrolling) and evicts least-recently-used pages beyond a pixel budget.
 */
export class AtlasCache {
  private pages = new Map<string, AtlasPage>()
  private inflight = new Map<string, AbortController>()
  private failed = new Map<string, number>()
  private wanted: { key: string; url: string }[] = []
  private listeners = new Set<Listener>()
  private pixels = 0
  /** Called when a response carries another rev than the one asked for (the dataset changed under us). */
  onStale: (() => void) | null = null

  private readonly maxPixels: number
  private readonly maxParallel: number

  constructor(maxPixels = 24_000_000, maxParallel = 4) {
    this.maxPixels = maxPixels
    this.maxParallel = maxParallel
  }

  key(s: Scope, cell: number, page: number): string {
    return `${scopeKey(s)}|${cell}|${page}`
  }

  get(key: string): AtlasPage | undefined {
    const p = this.pages.get(key)
    if (p) {
      this.pages.delete(key)
      this.pages.set(key, p)
    }
    return p
  }

  has(key: string): boolean {
    return this.pages.has(key)
  }

  subscribe(l: Listener): () => void {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  private notify(): void {
    for (const l of this.listeners) l()
  }

  /** The pages to hold, most important first. */
  want(reqs: { key: string; url: string }[]): void {
    this.wanted = reqs
    const keep = new Set(reqs.map((r) => r.key))
    for (const [k, ac] of this.inflight) {
      if (!keep.has(k)) {
        ac.abort()
        this.inflight.delete(k)
      }
    }
    this.pump()
  }

  private pump(): void {
    const now = Date.now()
    for (const r of this.wanted) {
      if (this.inflight.size >= this.maxParallel) return
      if (this.pages.has(r.key) || this.inflight.has(r.key)) continue
      const failedAt = this.failed.get(r.key)
      if (failedAt && now - failedAt < 3000) continue
      void this.load(r.key, r.url)
    }
  }

  private async load(key: string, url: string): Promise<void> {
    const ac = new AbortController()
    this.inflight.set(key, ac)
    try {
      const res = await globalThis.fetch(url, { signal: ac.signal })
      if (!res.ok) throw new Error(`atlas ${res.status}`)
      const wantRev = new URL(url, 'http://x').searchParams.get('rev')
      const gotRev = res.headers.get('X-Dataset-Rev')
      if (wantRev && gotRev && wantRev !== gotRev) {
        this.onStale?.()
        throw new Error('stale rev')
      }
      const bitmap = await createImageBitmap(await res.blob())
      if (ac.signal.aborted) {
        bitmap.close()
        return
      }
      const page: AtlasPage = {
        bitmap,
        cols: Number(res.headers.get('X-Atlas-Cols')) || ATLAS_COLS,
        cell: Number(res.headers.get('X-Atlas-Cell')) || 0,
        count: Number(res.headers.get('X-Atlas-Count')) || 0,
      }
      this.pages.set(key, page)
      this.pixels += bitmap.width * bitmap.height
      this.failed.delete(key)
      this.evict()
      this.notify()
    } catch (e) {
      if ((e as Error).name !== 'AbortError') {
        this.failed.set(key, Date.now())
        setTimeout(() => this.pump(), 3100)
      }
    } finally {
      if (this.inflight.get(key) === ac) this.inflight.delete(key)
      this.pump()
    }
  }

  private evict(): void {
    const keep = new Set(this.wanted.map((r) => r.key))
    for (const [k, p] of this.pages) {
      if (this.pixels <= this.maxPixels) break
      if (keep.has(k)) continue
      p.bitmap.close()
      this.pixels -= p.bitmap.width * p.bitmap.height
      this.pages.delete(k)
    }
  }

  clear(): void {
    for (const ac of this.inflight.values()) ac.abort()
    this.inflight.clear()
    for (const p of this.pages.values()) p.bitmap.close()
    this.pages.clear()
    this.pixels = 0
    this.notify()
  }
}

export const atlasCache = new AtlasCache()

/** Metadata rows (id, label, meta) per page of the filtered list; ids come from here. */
export class RowsCache {
  private pages = new Map<string, SampleRow[]>()
  private inflight = new Map<string, Promise<SampleRow[]>>()
  private listeners = new Set<Listener>()
  onStale: (() => void) | null = null

  private readonly maxPages: number

  constructor(maxPages = 80) {
    this.maxPages = maxPages
  }

  key(s: Scope, page: number): string {
    return `${scopeKey(s)}|${page}`
  }

  peek(s: Scope, page: number): SampleRow[] | undefined {
    return this.pages.get(this.key(s, page))
  }

  subscribe(l: Listener): () => void {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  /** Fetch (once) one page of rows. Rejects when the dataset moved on to another rev. */
  load(s: Scope, page: number, url: string): Promise<SampleRow[]> {
    const key = this.key(s, page)
    const hit = this.pages.get(key)
    if (hit) return Promise.resolve(hit)
    const pending = this.inflight.get(key)
    if (pending) return pending
    const p = (async () => {
      const res = await globalThis.fetch(url)
      if (!res.ok) throw new Error(`samples ${res.status}`)
      const body = (await res.json()) as { rev: string; samples: SampleRow[] }
      if (body.rev !== s.rev) {
        this.onStale?.()
        throw new Error('stale rev')
      }
      this.pages.set(key, body.samples)
      while (this.pages.size > this.maxPages) this.pages.delete(this.pages.keys().next().value as string)
      for (const l of this.listeners) l()
      return body.samples
    })().finally(() => this.inflight.delete(key))
    this.inflight.set(key, p)
    return p
  }

  clear(): void {
    this.pages.clear()
    for (const l of this.listeners) l()
  }
}

export const rowsCache = new RowsCache()
