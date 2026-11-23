import type { components } from '../../api/client'

export type AppSettings = components['schemas']['AppSettings']
export type GenerateSettings = components['schemas']['GenerateSettings']
export type StudioSettings = components['schemas']['StudioSettings']
export type GenPresetApplied = components['schemas']['GenPresetApplied']
export type CaptureResponse = components['schemas']['CaptureResponse']
export type StudioVictim = components['schemas']['StudioVictim']
export type DatasetInfo = components['schemas']['DatasetInfo']

/** Number of fake/decoy subtypes the pose sampler knows (`SYNTH_FAKE_SUBTYPES`). */
const FAKES = 16
/** Class lists of `SYNTH_CLASS_PRESETS` by preset index: [smileys, cognitive, individual fakes]. */
const PRESET_SHAPE: [number, number, number][] = [
  [3, 0, 0], // 4-class: happy/sad/neutral + unknown
  [3, 1, 0], // 5-class: + cognitive
  [3, 0, FAKES], // all, individual fakes
  [3, 0, 0], // valid smileys
  [1, 0, 0],
  [1, 0, 0],
  [1, 0, 0],
  [0, 1, 0], // cognitive only
  [0, 0, FAKES], // unknown / invalid geometry only
]
/** Presets whose classes include the grouped "unknown" bucket. */
const HAS_UNKNOWN = new Set([0, 1])

/** How many classes a generation will produce (an estimate: Fast 2D groups all fakes into "unknown" when asked to). */
export function classCount(preset: number, groupUnknown: boolean): number {
  const idx = PRESET_SHAPE[preset] ? preset : 1 // unknown index: the 5-class default
  const [sm, cog, fakes] = PRESET_SHAPE[idx]
  const unknown = HAS_UNKNOWN.has(idx) || (fakes > 0 && groupUnknown) ? 1 : 0
  return sm + cog + (groupUnknown ? unknown : fakes + unknown)
}

/** Expected samples per class for a generation (samples are spread evenly over the classes). */
export function samplesPerClass(samples: number, preset: number, groupUnknown: boolean): number {
  return Math.max(1, Math.round(samples / Math.max(1, classCount(preset, groupUnknown))))
}

/** `datasets/<name>` from a free name (spaces and odd characters collapse to `_`). Empty names fall back to `dataset`. */
export function outDirFor(name: string): string {
  const clean = name.trim().replace(/[^\w.-]+/g, '_').replace(/^[._]+|_+$/g, '')
  return `datasets/${clean || 'dataset'}`
}

/** The dataset name part of an `out_dir` (`datasets/foo` -> `foo`). */
export const datasetName = (outDir: string): string => outDir.replace(/^datasets\//, '').replace(/\/+$/, '')

/** Settings after applying a generation preset: the server returns the new `data.generate` and smiley style. */
export function applyGenPreset(settings: AppSettings, applied: GenPresetApplied): AppSettings {
  return {
    ...settings,
    data: { ...settings.data, generate: applied.generate, studio: { ...settings.data.studio, smiley: applied.smiley } },
  }
}

/** The meta of a `data.victim` frame (same shape as the capture response, minus the timing). */
export type CaptureMeta = Omit<CaptureResponse, 'ms'> & { ms?: number }

export interface CaptureEntry {
  seq: number
  meta: CaptureMeta
  /** Small JPEG data URL of the frame (drawn from the canvas), when it could be taken. */
  thumb?: string
}

export function asCaptureMeta(meta: unknown): CaptureMeta | null {
  const m = meta as Partial<CaptureMeta> | null
  return m && typeof m.capture_seq === 'number' && typeof m.label === 'string' ? (m as CaptureMeta) : null
}

/** Newest-first history with `seq` unique (a re-delivered frame replaces its entry) and at most `max` entries. */
export function pushCapture(history: CaptureEntry[], entry: CaptureEntry, max = 8): CaptureEntry[] {
  return [entry, ...history.filter((h) => h.seq !== entry.seq)].slice(0, max)
}

/** Counts of the studio's victims per category (for the category chips). */
export function categoryCounts(victims: Pick<StudioVictim, 'category'>[]): Record<string, number> {
  const c: Record<string, number> = { all: victims.length, smiley: 0, cognitive: 0, fake: 0 }
  for (const v of victims) c[v.category] = (c[v.category] ?? 0) + 1
  return c
}

/** Class counts out of a run's metric rows (`{event: 'class_count', label, count}`), largest first. */
export function classCountsFromMetrics(rows: Record<string, unknown>[]): { label: string; count: number }[] {
  return rows
    .filter((r) => r.event === 'class_count' && typeof r.label === 'string' && typeof r.count === 'number')
    .map((r) => ({ label: r.label as string, count: r.count as number }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label))
}
