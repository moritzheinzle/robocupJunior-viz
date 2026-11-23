import { useEffect, useMemo, useRef } from 'react'
import { create } from 'zustand'
import { api } from '../../../api/client'
import { settingsQuery, useSettings, type AppSettings } from '../../../api/queries/settings'
import { queryClient } from '../../../api/queryClient'

/** The eval form lives in the `eval` settings section (server side). Only the drawer's open state is per viewer. */
export type EvalSettings = AppSettings['eval']

export interface EvalConfig {
  /** Combo ids; null until the user touched the list (then the server defaults apply). */
  selected: string[] | null
  maxSimS: number
  speed: number
  camHz: number
  /** User-added `file:<path>` / `tab:<id>` refs. */
  extra: string[]
}

export const EVAL_DEFAULTS: EvalConfig = { selected: null, maxSimS: 120, speed: 0.28, camHz: 12, extra: [] }

export const fromSettings = (e: EvalSettings | undefined): EvalConfig =>
  e
    ? { selected: e.selected ?? null, maxSimS: e.max_sim_s, speed: e.speed, camHz: e.cam_hz, extra: e.extra_combos }
    : EVAL_DEFAULTS

/** Values being saved. Zustand notifies synchronously, so a control reflects its change in the same event (the
 * settings query cache only notifies on a later tick, which would flash the old value into a controlled input). */
const useDraft = create<{ draft: Partial<EvalConfig> }>(() => ({ draft: {} }))

export function useEvalConfig(): EvalConfig {
  const { data } = useSettings()
  const draft = useDraft((d) => d.draft)
  return useMemo(() => ({ ...fromSettings(data?.eval), ...draft }), [data, draft])
}

const PATHS: Record<keyof EvalConfig, string> = {
  selected: 'eval.selected',
  maxSimS: 'eval.max_sim_s',
  speed: 'eval.speed',
  camHz: 'eval.cam_hz',
  extra: 'eval.extra_combos',
}

const FIELD: Record<keyof EvalConfig, keyof EvalSettings> = {
  selected: 'selected',
  maxSimS: 'max_sim_s',
  speed: 'speed',
  camHz: 'cam_hz',
  extra: 'extra_combos',
}

let inflight = 0
let chain: Promise<unknown> = Promise.resolve()

/**
 * Persist form changes in the settings (one validated merge-patch per field). The values go into a draft first so
 * controls answer at once. Writes run in order, and a server reply only replaces the cache once the last write
 * finished (an earlier reply would flash an outdated value). A rejected patch re-reads the server state.
 */
export function setEvalConfig(c: Partial<EvalConfig>): Promise<void> {
  const fields = Object.entries(c) as [keyof EvalConfig, unknown][]
  useDraft.setState((d) => ({ draft: { ...d.draft, ...c } }))
  inflight += 1
  const run = chain.then(async () => {
    try {
      for (const [k, v] of fields) {
        const { data, error } = await api.PATCH('/api/settings', { body: { eval: { [FIELD[k]]: v } } })
        if (error || !data) throw new Error(`could not save ${PATHS[k]}`)
        if (inflight === 1) queryClient.setQueryData(settingsQuery.queryKey, data)
      }
    } catch (e) {
      void queryClient.invalidateQueries({ queryKey: settingsQuery.queryKey })
      throw e
    } finally {
      inflight -= 1
      // after the query cache has notified its subscribers, so the new server value is already rendered
      setTimeout(() => inflight === 0 && useDraft.setState({ draft: {} }), 50)
    }
  })
  chain = run.catch(() => undefined)
  return run
}

// -- legacy localStorage values (`rcj.arena.eval`) -------------------------------------------------------------------

export const LEGACY_KEY = 'rcj.arena.eval'
const OPEN_KEY = 'rcj.arena.evalOpen'

const inRange = (v: unknown, lo: number, hi: number): v is number => typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi

/**
 * Settings patch for the old localStorage values. A field migrates only while the server still has its default, so
 * values already saved on the server win. Invalid or out-of-range legacy values are dropped.
 */
export function legacyEvalPatch(legacy: unknown, server: EvalConfig): Partial<Record<keyof EvalConfig, unknown>> {
  const l = (legacy && typeof legacy === 'object' ? legacy : {}) as Record<string, unknown>
  const out: Partial<Record<keyof EvalConfig, unknown>> = {}
  if (server.selected === null && Array.isArray(l.selected) && l.selected.every((x) => typeof x === 'string' && x.length > 0 && x.length <= 512) && l.selected.length <= 96) {
    out.selected = l.selected
  }
  if (server.maxSimS === EVAL_DEFAULTS.maxSimS && inRange(l.maxSimS, 2, 600) && l.maxSimS !== server.maxSimS) out.maxSimS = l.maxSimS
  if (server.speed === EVAL_DEFAULTS.speed && inRange(l.speed, 0.1, 0.6) && l.speed !== server.speed) out.speed = l.speed
  if (server.camHz === EVAL_DEFAULTS.camHz && inRange(l.camHz, 1, 60) && l.camHz !== server.camHz) out.camHz = l.camHz
  return out
}

/** One-time move of the old localStorage form values into the settings; the old key is removed afterwards. */
export async function migrateLegacyEval(server: EvalConfig, apply: (c: Partial<EvalConfig>) => Promise<void> = setEvalConfig): Promise<boolean> {
  let raw: string | null = null
  try {
    raw = localStorage.getItem(LEGACY_KEY)
  } catch {
    return false
  }
  if (raw === null) return false
  let legacy: unknown = null
  try {
    legacy = JSON.parse(raw)
  } catch {
    /* corrupt: nothing to migrate, drop it */
  }
  try {
    const patch = legacyEvalPatch(legacy, server)
    if (Object.keys(patch).length) await apply(patch as Partial<EvalConfig>)
    const open = (legacy as { open?: unknown } | null)?.open
    if (typeof open === 'boolean' && localStorage.getItem(OPEN_KEY) === null) localStorage.setItem(OPEN_KEY, open ? '1' : '0')
    localStorage.removeItem(LEGACY_KEY)
    return true
  } catch {
    return false // keep the key, try again on the next load
  }
}

// -- drawer state (per viewer) ---------------------------------------------------------------------------------------

interface EvalUi {
  open: boolean
  setOpen: (o: boolean) => void
  toggle: () => void
}

function loadOpen(): boolean {
  try {
    const own = localStorage.getItem(OPEN_KEY)
    if (own !== null) return own === '1'
    const legacy = JSON.parse(localStorage.getItem(LEGACY_KEY) ?? '{}') as { open?: unknown }
    return legacy.open === true
  } catch {
    return false
  }
}

export const useEvalUi = create<EvalUi>((set, get) => {
  const upd = (open: boolean) => {
    set({ open })
    try {
      localStorage.setItem(OPEN_KEY, open ? '1' : '0')
    } catch {
      /* ignore */
    }
  }
  return { open: loadOpen(), setOpen: upd, toggle: () => upd(!get().open) }
})

/** Mount once (the Arena does): moves the old localStorage values into the settings as soon as those are loaded. */
export function useEvalMigration(): void {
  const { data } = useSettings()
  const done = useRef(false)
  useEffect(() => {
    if (!data || done.current) return
    done.current = true
    void migrateLegacyEval(fromSettings(data.eval))
  }, [data])
}
