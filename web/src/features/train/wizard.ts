import type { components } from '../../api/client'
import type { JobInfo } from '../jobs/jobs'

export type WizardPlan = components['schemas']['WizardPlan']
export type WizardResult = components['schemas']['WizardResult']
export type WizardSize = WizardPlan['size']

export const WIZARD_KIND = 'train.wizard'

export type StageState = 'pending' | 'running' | 'done' | 'failed' | 'cancelled'
export interface StageRow {
  key: string
  label: string
  state: StageState
  text: string
}

const STATES: readonly string[] = ['pending', 'running', 'done', 'failed', 'cancelled']

/** The live `detail` of the wizard job (`job:<id>`): the stage list. Anything malformed is dropped (null). */
export function parseWizardDetail(v: unknown): StageRow[] | null {
  if (!v || typeof v !== 'object') return null
  const raw = (v as { stages?: unknown }).stages
  if (!Array.isArray(raw)) return null
  const rows: StageRow[] = []
  for (const r of raw) {
    if (!r || typeof r !== 'object') return null
    const o = r as Record<string, unknown>
    if (typeof o.key !== 'string' || typeof o.label !== 'string') return null
    rows.push({ key: o.key, label: o.label, state: STATES.includes(String(o.state)) ? (o.state as StageState) : 'pending', text: typeof o.text === 'string' ? o.text : '' })
  }
  return rows
}

export type WizardPhase = 'idle' | 'running' | 'succeeded' | 'failed' | 'cancelled'

export function wizardPhase(job: JobInfo | null): WizardPhase {
  if (!job) return 'idle'
  return job.state === 'queued' || job.state === 'running' ? 'running' : job.state
}

/** "Stage 3 of 4": 1-based index of the running, failed or cancelled stage; null before anything started. */
export function stageCounter(rows: StageRow[]): { index: number; total: number } | null {
  const i = rows.findIndex((r) => r.state === 'running' || r.state === 'failed' || r.state === 'cancelled')
  const idx = i >= 0 ? i : rows.length > 0 && rows.every((r) => r.state === 'done') ? rows.length - 1 : -1
  return idx < 0 ? null : { index: idx + 1, total: rows.length }
}

/** The error of a failed job without the exception class prefix the server adds ("StageError: ..."). */
export function failureText(job: JobInfo): string {
  const e = job.error ?? 'The wizard failed'
  return e.replace(/^[A-Za-z]*Error:\s*/, '')
}
