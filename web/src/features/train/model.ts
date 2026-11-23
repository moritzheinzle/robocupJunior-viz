import type { components } from '../../api/client'
import { formatDuration } from '../../lib/format'

export type TrainSettings = components['schemas']['TrainSettings']
export type TesterModelInfo = components['schemas']['TesterModelInfo']
export type Perturb = components['schemas']['Perturb']
export type PredictResponse = components['schemas']['PredictResponse']
export type RunRecord = components['schemas']['RunRecord']

export type MetricRow = Record<string, unknown>

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

/** Key under which a metric row is stored: one row per epoch, one `final`, one `eval`. Anything else is kept as is. */
function metricKey(r: MetricRow, i: number): string {
  if (r.event === 'epoch' && num(r.epoch) != null) return `epoch:${r.epoch}`
  if (r.event === 'final' || r.event === 'eval') return String(r.event)
  return `row:${i}:${JSON.stringify(r)}`
}

/**
 * Fold new metric rows into the known ones. The REST backlog and the `run.metrics:<id>` pushes overlap, so rows are
 * keyed (epoch rows by epoch) and a later row replaces an earlier one. Epoch rows come out sorted by epoch.
 */
export function mergeMetrics(prev: MetricRow[], incoming: MetricRow[]): MetricRow[] {
  const map = new Map<string, MetricRow>()
  prev.forEach((r, i) => map.set(metricKey(r, i), r))
  incoming.forEach((r, i) => map.set(metricKey(r, prev.length + i), r))
  const rows = [...map.values()]
  const epochs = rows.filter((r) => r.event === 'epoch').sort((a, b) => Number(a.epoch) - Number(b.epoch))
  return [...epochs, ...rows.filter((r) => r.event !== 'epoch')]
}

export interface Curves {
  /** uPlot AlignedData: [epoch, train, val]. */
  loss: [number[], (number | null)[], (number | null)[]]
  acc: [number[], (number | null)[], (number | null)[]]
  /** Epoch with the best validation accuracy (null before the first epoch). */
  best: { epoch: number; valAcc: number } | null
  lastEpoch: number
  /** Total epochs planned (from the rows), for the x scale. */
  epochs: number
}

/** Metric rows (`event=epoch`) to the two chart datasets. Other events are ignored. */
export function curvesFromMetrics(rows: MetricRow[]): Curves {
  const ep = rows.filter((r) => r.event === 'epoch' && num(r.epoch) != null).sort((a, b) => Number(a.epoch) - Number(b.epoch))
  const x = ep.map((r) => Number(r.epoch))
  const col = (k: string) => ep.map((r) => num(r[k]))
  let best: Curves['best'] = null
  for (const r of ep) {
    const v = num(r.val_acc)
    if (v != null && (!best || v > best.valAcc)) best = { epoch: Number(r.epoch), valAcc: v }
  }
  return {
    loss: [x, col('train_loss'), col('val_loss')],
    acc: [x, col('train_acc'), col('val_acc')],
    best,
    lastEpoch: x.length ? x[x.length - 1] : 0,
    epochs: ep.reduce((m, r) => Math.max(m, num(r.epochs) ?? 0), 0),
  }
}

export interface FinalStats {
  accuracy: number
  macroF1: number
  msPerRoi: number
  params: number | null
  onnxKb: number | null
}

export function finalFromMetrics(rows: MetricRow[]): FinalStats | null {
  const r = rows.find((x) => x.event === 'final')
  if (!r) return null
  return { accuracy: num(r.accuracy) ?? 0, macroF1: num(r.macro_f1) ?? 0, msPerRoi: num(r.ms_per_roi) ?? 0, params: num(r.params), onnxKb: num(r.onnx_kb) }
}

/** Live `detail` payload of a train job on topic `job:<id>`. */
export interface TrainDetail {
  phase: string
  epoch: number
  epochs: number
  batch: number
  batches: number
  etaS: number
  elapsedS: number
}

export function parseDetail(v: unknown): TrainDetail | null {
  if (!v || typeof v !== 'object') return null
  const o = v as Record<string, unknown>
  const epoch = num(o.epoch)
  const epochs = num(o.epochs)
  if (typeof o.phase !== 'string' || epoch == null || epochs == null) return null
  return { phase: o.phase, epoch, epochs, batch: num(o.batch) ?? 0, batches: num(o.batches) ?? 0, etaS: num(o.eta_s) ?? 0, elapsedS: num(o.elapsed_s) ?? 0 }
}

/** Overall fraction 0..1 from epoch and batch (smoother than the per-epoch job progress). */
export function detailFraction(d: TrainDetail): number {
  if (d.epochs <= 0) return 0
  if (d.phase === 'export') return 1
  const inEpoch = d.phase === 'val' ? 1 : d.batches > 0 ? d.batch / d.batches : 0
  return Math.min(1, ((d.epoch - 1) + inEpoch) / d.epochs)
}

const PHASES: Record<string, string> = { train: 'Training', val: 'Validating', export: 'Exporting ONNX' }

export function detailText(d: TrainDetail): string {
  const phase = PHASES[d.phase] ?? d.phase
  if (d.phase === 'export') return phase
  const batch = d.phase === 'train' && d.batches > 0 ? ` · batch ${d.batch}/${d.batches}` : ''
  const eta = d.etaS > 0 ? ` · ETA ${formatDuration(d.etaS)}` : ''
  return `${phase} · epoch ${d.epoch}/${d.epochs}${batch}${eta}`
}

export interface ConfusionCell {
  row: number
  col: number
  count: number
  /** Share of the true class (row) 0..1: the colour intensity. */
  frac: number
  diagonal: boolean
}

/** Row-normalised cells of a confusion matrix (rows = true class, columns = predicted). */
export function confusionCells(matrix: number[][]): ConfusionCell[] {
  const cells: ConfusionCell[] = []
  matrix.forEach((r, i) => {
    const total = r.reduce((a, b) => a + b, 0)
    r.forEach((count, j) => cells.push({ row: i, col: j, count, frac: total > 0 ? count / total : 0, diagonal: i === j }))
  })
  return cells
}

/** Background for a cell: a mix of text and background colour, so it follows the theme. Intensity 6..86 %. */
export const cellMix = (frac: number): number => Math.round(6 + Math.min(1, Math.max(0, frac)) * 80)

export interface PerClassRow {
  class: string
  precision: number
  recall: number
  f1: number
  support: number
}

export function asPerClass(v: unknown): PerClassRow[] {
  if (!Array.isArray(v)) return []
  return v
    .filter((r): r is Record<string, unknown> => !!r && typeof r === 'object')
    .map((r) => ({ class: String(r.class ?? ''), precision: num(r.precision) ?? 0, recall: num(r.recall) ?? 0, f1: num(r.f1) ?? 0, support: num(r.support) ?? 0 }))
}

export interface Confusion {
  classes: string[]
  matrix: number[][]
}

export function asConfusion(v: unknown): Confusion | null {
  const o = v as { classes?: unknown; matrix?: unknown } | null
  if (!o || !Array.isArray(o.classes) || !Array.isArray(o.matrix)) return null
  return { classes: o.classes.map(String), matrix: (o.matrix as unknown[]).map((r) => (Array.isArray(r) ? r.map((n) => Number(n) || 0) : [])) }
}

export interface ErrorRow {
  id: number
  true: string
  pred: string
  conf: number
}

export function asErrors(v: unknown): ErrorRow[] {
  if (!Array.isArray(v)) return []
  return v
    .filter((r): r is Record<string, unknown> => !!r && typeof r === 'object' && num((r as Record<string, unknown>).id) != null)
    .map((r) => ({ id: Number(r.id), true: String(r.true ?? ''), pred: String(r.pred ?? ''), conf: num(r.conf) ?? 0 }))
}

export interface ErrorFilter {
  /** Empty string = any. */
  trueClass: string
  predClass: string
  /** Keep only confident mistakes (conf >= this). */
  minConf: number
}

export const NO_FILTER: ErrorFilter = { trueClass: '', predClass: '', minConf: 0 }

/** The misclassified-samples list after the filter, most confident mistakes first. */
export function filterErrors(errors: ErrorRow[], f: ErrorFilter): ErrorRow[] {
  return errors
    .filter((e) => (!f.trueClass || e.true === f.trueClass) && (!f.predClass || e.pred === f.predClass) && e.conf >= f.minConf)
    .sort((a, b) => b.conf - a.conf || a.id - b.id)
}

export const DEFAULT_PERTURB: Perturb = { noise: 0, brightness: 0, rotation: 0, blur: 0, hflip: false }

export const isNeutral = (p: Perturb): boolean => p.noise === 0 && p.brightness === 0 && p.rotation === 0 && p.blur < 3 && !p.hflip

/** Model option label: name, with the classes count when the sidecar is known. */
export function modelLabel(m: TesterModelInfo): string {
  const src = m.source === 'run' ? 'run' : m.source === 'models' ? 'models' : 'file'
  return `${m.name} (${src})`
}

/** `data:` URL of a base64 PNG. */
export const pngUrl = (b64: string): string => `data:image/png;base64,${b64}`

/** Newest model first: runs and fresh exports are what the user just trained. */
export function defaultModel(models: TesterModelInfo[], current: string | null): string | null {
  if (current && models.some((m) => m.id === current)) return current
  return [...models].sort((a, b) => b.mtime - a.mtime)[0]?.id ?? null
}

export interface PredictInput {
  model: string | null
  source: 'sample' | 'upload'
  dataset: string | null
  sampleId: number | null
  uploadB64: string | null
  perturb: Perturb
}

export type PredictBody = components['schemas']['PredictBody']

/** The `/api/tester/predict` body for the current inputs, or null while something is missing. */
export function buildPredictBody(i: PredictInput): PredictBody | null {
  if (!i.model) return null
  if (i.source === 'upload') return i.uploadB64 ? { model: i.model, image_b64: i.uploadB64, perturb: i.perturb } : null
  return i.dataset && i.sampleId != null ? { model: i.model, dataset: i.dataset, sample_id: i.sampleId, perturb: i.perturb } : null
}

/** Base64 payload of a `data:` URL. */
export const b64FromDataUrl = (u: string): string => u.slice(u.indexOf(',') + 1)

export const sampleUrl = (dataset: string, id: number, rev = ''): string => `/api/datasets/${encodeURIComponent(dataset)}/samples/${id}/image${rev ? `?v=${encodeURIComponent(rev)}` : ''}`
