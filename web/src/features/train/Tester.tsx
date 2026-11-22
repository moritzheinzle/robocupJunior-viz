import { Dices, FlaskConical, ImageUp, RotateCcw } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { api } from '../../api/client'
import { getPath, useSettings } from '../../api/queries/settings'
import { Badge, Button, Card, EmptyState, IconButton, KeyHint, PropRow, Section, Segmented, Select, Slider, Spinner, Switch, cx } from '../../ds'
import { formatMs } from '../../lib/format'
import { useDatasets } from '../data/api'
import { detailOf, randomSampleId, readAsDataUrl, useSamples, useTesterModels } from './api'
import { TesterEval } from './TesterEval'
import {
  DEFAULT_PERTURB,
  b64FromDataUrl,
  buildPredictBody,
  defaultModel,
  isNeutral,
  modelLabel,
  pngUrl,
  sampleUrl,
  type PredictBody,
  type PredictResponse,
} from './model'
import { LivePredictor } from './predictor'
import { useTester } from './testerStore'
import s from './Train.module.css'

const PAGE = 40

/** Live predict: any input or perturbation change is debounced; only the newest answer is shown. */
function useLivePredict(): void {
  const model = useTester((t) => t.model)
  const source = useTester((t) => t.source)
  const dataset = useTester((t) => t.dataset)
  const sampleId = useTester((t) => t.sampleId)
  const uploadUrl = useTester((t) => t.uploadUrl)
  const perturb = useTester((t) => t.perturb)
  const predictor = useRef<LivePredictor<PredictBody, PredictResponse> | null>(null)
  useEffect(() => {
    const set = useTester.getState().set
    predictor.current = new LivePredictor<PredictBody, PredictResponse>({
      delayMs: 120,
      run: async (body, signal) => {
        const { data, error, response } = await api.POST('/api/tester/predict', { body, signal })
        if (!data) throw new Error(detailOf(error) || `predict failed (${response.status})`)
        return data
      },
      onResult: (result) => set({ result, error: null }),
      onError: (e) => set({ error: e instanceof Error ? e.message : 'predict failed', result: null }),
      onBusy: (busy) => set({ busy }),
    })
    return () => predictor.current?.dispose()
  }, [])
  useEffect(() => {
    const body = buildPredictBody({ model, source, dataset, sampleId, uploadB64: uploadUrl ? b64FromDataUrl(uploadUrl) : null, perturb })
    if (!body) {
      predictor.current?.cancel()
      useTester.getState().set({ result: null, error: null })
      return
    }
    predictor.current?.request(body)
  }, [model, source, dataset, sampleId, uploadUrl, perturb])
}

function ModelCard() {
  const { data: models = [], isLoading } = useTesterModels()
  const model = useTester((t) => t.model)
  const set = useTester((t) => t.set)
  const picked = defaultModel(models, model)
  useEffect(() => {
    if (picked !== model) set({ model: picked })
  }, [picked, model, set])
  const info = models.find((m) => m.id === picked)
  return (
    <Section title="Model" card>
      <Select
        size="sm"
        className={s.fullSelect}
        aria-label="Model"
        placeholder={isLoading ? 'Loading…' : 'No models found'}
        value={picked ?? ''}
        options={models.map((m) => ({ value: m.id, label: modelLabel(m) }))}
        onChange={(v) => set({ model: v })}
      />
      {info && (
        <dl className={s.facts} data-testid="tester-model-info">
          <dt>Input</dt>
          <dd>{info.input_size ? `${info.input_size} px, ${info.preprocess ?? 'gray'}` : 'unknown'}</dd>
          <dt>Classes</dt>
          <dd>{info.classes.length ? info.classes.join(', ') : 'no labels file'}</dd>
          <dt>Size</dt>
          <dd>{info.size_kb.toFixed(0)} kB{info.arch ? ` · ${info.arch}` : ''}</dd>
        </dl>
      )}
    </Section>
  )
}

function SamplePicker() {
  const { data: datasets = [] } = useDatasets()
  const { data: settings } = useSettings()
  const dataset = useTester((t) => t.dataset)
  const cls = useTester((t) => t.classFilter)
  const page = useTester((t) => t.page)
  const sampleId = useTester((t) => t.sampleId)
  const set = useTester((t) => t.set)
  // default dataset: the one being trained on, else the first
  const wanted = dataset && datasets.some((d) => d.name === dataset) ? dataset : (datasets.find((d) => d.name === getPath(settings, 'train.dataset'))?.name ?? datasets[0]?.name ?? null)
  useEffect(() => {
    if (wanted !== dataset) set({ dataset: wanted, page: 0 })
  }, [wanted, dataset, set])
  const info = datasets.find((d) => d.name === wanted)
  const q = useSamples(wanted, cls, page, PAGE)
  const total = q.data?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / PAGE))
  return (
    <>
      <PropRow label="Dataset">
        <Select size="sm" className={s.fullSelect} aria-label="Sample dataset" value={wanted ?? ''} options={datasets.map((d) => ({ value: d.name, label: `${d.name} (${d.count})` }))} onChange={(v) => set({ dataset: v, page: 0, classFilter: '', sampleId: null })} />
      </PropRow>
      <PropRow label="Class">
        <Select
          size="sm"
          className={s.fullSelect}
          aria-label="Sample class"
          value={cls || '__all'}
          options={[{ value: '__all', label: 'All classes' }, ...Object.keys(info?.classes ?? {}).sort().map((c) => ({ value: c, label: `${c} (${info?.classes[c]})` }))]}
          onChange={(v) => set({ classFilter: v === '__all' ? '' : v, page: 0 })}
        />
      </PropRow>
      <div className={s.pickerHead}>
        <Button size="sm" icon={<Dices />} onClick={() => void pickRandom()} disabled={!wanted || total === 0} data-testid="sample-random">
          Random <KeyHint keys="R" />
        </Button>
        <span className={cx(s.dim, 'tnum')}>
          {page * PAGE + 1}–{Math.min(total, (page + 1) * PAGE)} of {total}
        </span>
        <Button size="sm" aria-label="Previous page" disabled={page === 0} onClick={() => set({ page: page - 1 })}>
          ‹
        </Button>
        <Button size="sm" aria-label="Next page" disabled={page >= pages - 1} onClick={() => set({ page: page + 1 })}>
          ›
        </Button>
      </div>
      <div className={s.thumbs} data-testid="sample-grid" role="listbox" aria-label="Samples">
        {q.data?.ids.map((r) => (
          <button key={r.id} type="button" role="option" aria-selected={r.id === sampleId} title={`#${r.id} ${r.label}`} className={cx(s.thumb, r.id === sampleId && s.thumbOn)} onClick={() => set({ sampleId: r.id })}>
            <img src={sampleUrl(wanted!, r.id, q.data?.rev)} alt={`Sample ${r.id} ${r.label}`} loading="lazy" />
          </button>
        ))}
      </div>
    </>
  )
}

/** Pick a random sample of the current dataset/class (also bound to `R`). */
export async function pickRandom(): Promise<void> {
  const t = useTester.getState()
  if (!t.dataset) return
  const { data } = await api.GET('/api/datasets/{name}/samples', { params: { path: { name: t.dataset }, query: { offset: 0, limit: 1, ...(t.classFilter ? { class: t.classFilter } : {}) } } })
  const id = await randomSampleId(t.dataset, t.classFilter, data?.total ?? 0)
  if (id != null) t.set({ source: 'sample', sampleId: id })
}

function UploadPicker() {
  const url = useTester((t) => t.uploadUrl)
  const name = useTester((t) => t.uploadName)
  const set = useTester((t) => t.set)
  const input = useRef<HTMLInputElement>(null)
  const take = async (f: File | undefined) => {
    if (!f || !f.type.startsWith('image/')) return
    set({ uploadUrl: await readAsDataUrl(f), uploadName: f.name, source: 'upload' })
  }
  return (
    <div
      className={s.drop}
      data-testid="upload-drop"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault()
        void take(e.dataTransfer.files[0])
      }}
    >
      <input ref={input} type="file" accept="image/*" hidden aria-label="Upload image" data-testid="upload-input" onChange={(e) => void take(e.target.files?.[0])} />
      {url && <img className={s.uploadThumb} src={url} alt="Uploaded" />}
      <Button size="sm" icon={<ImageUp />} onClick={() => input.current?.click()}>
        {url ? 'Replace image…' : 'Choose image…'}
      </Button>
      <span className={s.dim}>{name || 'or drop an image here'}</span>
    </div>
  )
}

function InputCard() {
  const source = useTester((t) => t.source)
  const set = useTester((t) => t.set)
  return (
    <Section title="Input" card>
      <Segmented
        size="sm"
        className={s.fullSeg}
        aria-label="Input source"
        value={source}
        onChange={(v) => set({ source: v })}
        options={[
          { value: 'sample', label: 'Dataset sample' },
          { value: 'upload', label: 'Upload' },
        ]}
      />
      {source === 'sample' ? <SamplePicker /> : <UploadPicker />}
    </Section>
  )
}

function PerturbCard() {
  const p = useTester((t) => t.perturb)
  const set = useTester((t) => t.set)
  const upd = (patch: Partial<typeof p>) => set({ perturb: { ...p, ...patch } })
  return (
    <Section
      title="Perturbation"
      card
      actions={<IconButton size="sm" label="Reset perturbation" icon={<RotateCcw />} disabled={isNeutral(p)} onClick={() => set({ perturb: DEFAULT_PERTURB })} />}
    >
      <PropRow label="Noise" hint="Gaussian σ">
        <Slider aria-label="Noise" value={p.noise} min={0} max={35} step={1} onChange={(v) => upd({ noise: v })} />
      </PropRow>
      <PropRow label="Brightness">
        <Slider aria-label="Brightness" value={p.brightness} min={-80} max={80} step={1} onChange={(v) => upd({ brightness: v })} />
      </PropRow>
      <PropRow label="Blur" hint="Kernel, off below 3">
        <Slider aria-label="Blur" value={p.blur} min={0} max={7} step={1} onChange={(v) => upd({ blur: v })} />
      </PropRow>
      <PropRow label="Rotation" hint="Degrees">
        <Slider aria-label="Rotation" value={p.rotation} min={-180} max={180} step={1} onChange={(v) => upd({ rotation: v })} />
      </PropRow>
      <PropRow label="Flip">
        <Switch aria-label="Flip horizontally" checked={p.hflip} onChange={(v) => upd({ hflip: v })} />
      </PropRow>
    </Section>
  )
}

/** Class probabilities as monochrome bars: the prediction is solid, the others muted, the true class marked. */
function Probs({ r }: { r: PredictResponse }) {
  const rows = [...r.probs].sort((a, b) => b.prob - a.prob)
  return (
    <ul className={s.probs} data-testid="probs">
      {rows.map((p) => (
        <li key={p.label} className={cx(s.prob, p.label === r.pred && s.probTop)} data-label={p.label}>
          <span className={s.probName}>
            {p.label}
            {p.label === r.true_label && <span className={s.trueMark}>true</span>}
          </span>
          <span className={s.probTrack}>
            <span className={s.probFill} style={{ width: `${(p.prob * 100).toFixed(1)}%` }} />
          </span>
          <span className={cx(s.probVal, 'tnum')}>{(p.prob * 100).toFixed(1)}%</span>
        </li>
      ))}
    </ul>
  )
}

function ResultCard() {
  const r = useTester((t) => t.result)
  const busy = useTester((t) => t.busy)
  const err = useTester((t) => t.error)
  const source = useTester((t) => t.source)
  const dataset = useTester((t) => t.dataset)
  const sampleId = useTester((t) => t.sampleId)
  const uploadUrl = useTester((t) => t.uploadUrl)
  const { data: datasets = [] } = useDatasets()
  const original = source === 'upload' ? uploadUrl : dataset && sampleId != null ? sampleUrl(dataset, sampleId, datasets.find((d) => d.name === dataset)?.rev) : null
  if (!original) return <EmptyState icon={<FlaskConical />} title="Pick an input" description="Choose a dataset sample or upload an image, then bend it with the perturbation pad. The prediction updates as you drag." />
  const right = r?.true_label != null ? r.true_label === r.pred : null
  return (
    <Card className={s.result} data-testid="predict-result" data-pred={r?.pred ?? ''} aria-busy={busy}>
      <div className={s.imgPair}>
        <figure className={s.fig}>
          <img className={s.big} src={original} alt="Input" />
          <figcaption>Input</figcaption>
        </figure>
        <figure className={s.fig}>
          {r ? <img className={s.big} src={pngUrl(r.image_png_b64)} alt="Perturbed input" data-testid="perturbed" /> : <div className={cx(s.big, s.bigEmpty)}>{busy ? <Spinner size={16} /> : null}</div>}
          <figcaption>Perturbed</figcaption>
        </figure>
        <div className={s.verdict}>
          {r ? (
            <>
              <div className={s.pred} data-testid="pred-label">
                {r.pred}
              </div>
              <div className={cx(s.conf, 'tnum')}>{(r.conf * 100).toFixed(1)}%</div>
              <div className={s.verdictMeta}>
                {right != null && <Badge variant="outline">{right ? 'correct' : `wrong, true: ${r.true_label}`}</Badge>}
                <span className={cx(s.dim, 'tnum')}>{formatMs(r.infer_ms)}</span>
                {busy && <Spinner size={12} />}
              </div>
            </>
          ) : err ? (
            <div className={s.errText} data-testid="predict-error">
              {err}
            </div>
          ) : (
            <Spinner size={16} />
          )}
        </div>
      </div>
      {r && <Probs r={r} />}
    </Card>
  )
}

export function TesterTab() {
  useLivePredict()
  const models = useTesterModels()
  const noModels = models.isSuccess && models.data.length === 0
  return (
    <div className={s.tester} data-testid="tester-tab">
      <aside className={s.testerSide}>
        <ModelCard />
        <InputCard />
        <PerturbCard />
      </aside>
      <div className={s.testerMain}>
        {noModels ? <EmptyState icon={<FlaskConical />} title="No ONNX models yet" description="Train a model first. It appears here as soon as the run finishes." /> : <ResultCard />}
        <TesterEval />
      </div>
    </div>
  )
}

