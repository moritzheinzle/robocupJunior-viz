import { Dices, Hammer, Play, Trash2 } from 'lucide-react'
import { memo, useMemo, useState } from 'react'
import { Badge, Button, IconButton, KeyHint, NumberField, Progress, PropRow, Section, Segmented, Select } from '../../../ds'
import { formatBytes } from '../../../lib/format'
import { formatCombo } from '../../../lib/hotkeys'
import { resolveField } from '../../../lib/useSchemaField'
import { useJobs } from '../../jobs/jobs'
import { useTabs } from '../api'
import { deleteBenchmark, useBackends, useBenchmarks } from './api'
import { attachRunning, isBuild, runBuild, runStart, useBuild, type StartOutcome } from './follow'
import { configProblem, isTerminal, type BenchmarkMode, type EvolveConfig } from './model'
import { useEvolve } from './store'
import s from './Evolve.module.css'

type NumKey = { [K in keyof EvolveConfig]: EvolveConfig[K] extends number ? K : never }[keyof EvolveConfig]

const CONFIG_ROOT = 'EvolveConfigDto'
const BENCH_ROOT = 'BenchmarkRequest'

const MODES: { value: BenchmarkMode; label: string; hint: string }[] = [
  { value: 'synthetic', label: 'Synthetic', hint: 'Fast 2D smileys, CPU only' },
  { value: 'pack3d', label: 'Pack 3D', hint: 'PBR fisheye renders of the loaded maze' },
  { value: 'maze', label: 'Maze drive', hint: 'One automatic drive through the loaded maze' },
]

function ConfigNum({ k, label, hint, precision }: { k: NumKey; label: string; hint?: string; precision?: number }) {
  const spec = useMemo(() => resolveField(k, CONFIG_ROOT), [k])
  const value = useEvolve((e) => e.config[k])
  return (
    <PropRow label={label} hint={hint}>
      <NumberField size="sm" aria-label={label} value={value} min={spec?.min} max={spec?.max} step={spec?.step} precision={precision} onChange={(v) => useEvolve.getState().setConfig({ [k]: v })} />
    </PropRow>
  )
}

function BenchNum({ k, label, hint, precision, unit }: { k: 'num_samples' | 'holdout_frac' | 'seed' | 'maze_sim_s'; label: string; hint?: string; precision?: number; unit?: string }) {
  const spec = useMemo(() => resolveField(k, BENCH_ROOT), [k])
  const value = useEvolve((e) => e.benchmark[k])
  return (
    <PropRow label={label} hint={hint}>
      <NumberField size="sm" aria-label={label} value={value} min={spec?.min} max={spec?.max} step={spec?.step} precision={precision} unit={unit} onChange={(v) => useEvolve.getState().setBenchmark({ [k]: v })} />
      {k === 'seed' && <IconButton size="sm" label="Random seed" icon={<Dices />} onClick={() => useEvolve.getState().setBenchmark({ seed: Math.floor(Math.random() * 2 ** 31) })} />}
    </PropRow>
  )
}

const BenchmarkBuilder = memo(function BenchmarkBuilder() {
  const mode = useEvolve((e) => e.benchmark.mode)
  const selected = useEvolve((e) => e.benchmarkId)
  const { data: list } = useBenchmarks()
  const jobs = useJobs()
  const err = useBuild((b) => b.error)
  const followed = useBuild((b) => b.jobId)
  const building = jobs.find((j) => (j.id === followed || isBuild(j)) && (j.state === 'queued' || j.state === 'running')) ?? null
  const items = [...(list?.benchmarks ?? [])].reverse()
  return (
    <Section title="Benchmark" card>
      <Segmented<BenchmarkMode> size="sm" aria-label="Benchmark mode" value={mode} options={MODES.map((m) => ({ value: m.value, label: m.label }))} onChange={(v) => useEvolve.getState().setBenchmark({ mode: v })} />
      <p className={s.note}>{MODES.find((m) => m.value === mode)?.hint}</p>
      <BenchNum k="num_samples" label="Samples" />
      <BenchNum k="holdout_frac" label="Holdout" hint="share kept for validation" precision={2} />
      <BenchNum k="seed" label="Seed" />
      {mode === 'maze' && <BenchNum k="maze_sim_s" label="Drive time" unit="s" />}
      <div className={s.row}>
        <Button size="sm" icon={<Hammer />} loading={building != null} onClick={() => void runBuild()} data-testid="evolve-build">
          Build
        </Button>
        {building && (
          <span className={s.buildText} data-testid="evolve-build-progress">
            {building.progress_text || 'Building…'}
          </span>
        )}
      </div>
      {building && <Progress value={building.progress} label="Benchmark build" />}
      {err && (
        <p className={s.errText} role="alert" data-testid="evolve-build-error">
          {err}
        </p>
      )}
      <ul className={s.packs} aria-label="Cached benchmarks" data-testid="evolve-packs">
        {items.length === 0 && <li className={s.note}>No cached benchmark yet. Build one, then start.</li>}
        {items.map((b) => (
          <li key={b.id} className={s.pack} data-selected={b.id === selected || undefined}>
            <button type="button" className={s.packMain} aria-pressed={b.id === selected} onClick={() => useEvolve.getState().setBenchmarkId(b.id)} data-testid={`evolve-pack-${b.id}`}>
              <span className={s.packTop}>
                <span className={s.mono}>{b.id.slice(0, 7)}</span>
                <Badge variant="outline">{b.mode}</Badge>
              </span>
              <span className={s.packSub}>
                {b.n_samples} samples, {b.n_holdout} holdout, {b.n_positive} positive, {b.width}x{b.height}, {formatBytes(b.bytes)}
              </span>
            </button>
            <IconButton size="sm" label={`Delete benchmark ${b.id.slice(0, 7)}`} icon={<Trash2 />} onClick={() => void deleteBenchmark(b.id).then(() => b.id === selected && useEvolve.getState().setBenchmarkId(null))} />
          </li>
        ))}
      </ul>
      {list && (
        <p className={s.note}>
          Cache {formatBytes(list.cache_bytes)} of {formatBytes(list.cache_max_bytes)}, up to {list.cache_max_entries} packs. Old packs are evicted first.
        </p>
      )}
    </Section>
  )
})

const SearchConfig = memo(function SearchConfig() {
  const config = useEvolve((e) => e.config)
  const seedTab = useEvolve((e) => e.seedTab)
  const { data: backends } = useBackends()
  const { data: tabs } = useTabs()
  const problem = configProblem(config)
  return (
    <>
      <Section title="Search" card>
        <PropRow label="Backend">
          <Select
            size="sm"
            aria-label="Backend"
            className={s.fullSelect}
            value={config.backend}
            options={(backends?.backends ?? [{ name: config.backend, display_name: config.backend }]).map((b) => ({ value: b.name, label: b.display_name }))}
            onChange={(v) => useEvolve.getState().setConfig({ backend: v })}
          />
        </PropRow>
        <PropRow label="Target">
          <Select
            size="sm"
            aria-label="Target mode"
            className={s.fullSelect}
            value={config.target_mode}
            options={[{ value: 'roi_finder', label: 'ROI finder' }, { value: 'end_to_end', label: 'End to end' }]}
            onChange={(v) => useEvolve.getState().setConfig({ target_mode: v as EvolveConfig['target_mode'] })}
          />
        </PropRow>
        {config.target_mode === 'end_to_end' && (
          <PropRow label="Classifier" hint="ONNX under models/">
            <input className={s.textInput} aria-label="Classifier ONNX path" value={config.onnx_path} maxLength={256} onChange={(e) => useEvolve.getState().setConfig({ onnx_path: e.target.value })} />
          </PropRow>
        )}
        <ConfigNum k="population_size" label="Population" />
        <ConfigNum k="max_generations" label="Generations" />
        <ConfigNum k="num_nodes" label="Graph nodes" />
        <ConfigNum k="elite_count" label="Elites" />
        <ConfigNum k="workers" label="Workers" hint="parallel candidates" />
        <ConfigNum k="seed" label="Seed" />
        <PropRow label="Start from" hint="seed graph">
          <Select
            size="sm"
            aria-label="Seed tab"
            className={s.fullSelect}
            value={seedTab ?? ''}
            options={[{ value: '', label: 'Random start' }, ...(tabs?.tabs ?? []).map((t) => ({ value: t.id, label: t.name }))]}
            onChange={(v) => useEvolve.getState().setSeedTab(v || null)}
          />
        </PropRow>
        {problem && (
          <p className={s.errText} role="alert">
            {problem}
          </p>
        )}
      </Section>
      <Section title="Variation" card collapsible defaultOpen={false}>
        <ConfigNum k="mutation_rate" label="Mutation" precision={2} />
        <ConfigNum k="crossover_rate" label="Crossover" precision={2} />
      </Section>
      <Section title="Fitness" card collapsible defaultOpen={false}>
        <ConfigNum k="latency_weight" label="Latency" precision={3} hint="cost per ms" />
        <ConfigNum k="complexity_weight" label="Complexity" precision={3} hint="cost per node" />
        <ConfigNum k="fp_penalty_weight" label="False positives" precision={2} />
        <ConfigNum k="iou_threshold" label="IoU match" precision={2} hint="counts as a hit" />
      </Section>
    </>
  )
})

export function StartBar() {
  const benchmarkId = useEvolve((e) => e.benchmarkId)
  const config = useEvolve((e) => e.config)
  const state = useEvolve((e) => e.detail?.state ?? null)
  const running = state != null && !isTerminal(state)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState<StartOutcome | null>(null)
  const invalid = configProblem(config) != null
  const start = async () => {
    setBusy(true)
    const r = await runStart(null)
    setBusy(false)
    setNotice(r.ok ? null : r)
  }
  return (
    <div className={s.startBar}>
      {notice && (
        <div className={s.notice} role="alert" data-testid="evolve-start-notice" data-kind={notice.kind}>
          <span>{notice.text}</span>
          {notice.kind === 'busy' && (
            <Button size="sm" onClick={() => void attachRunning().then(() => setNotice(null))} data-testid="evolve-follow-running">
              Follow the running one
            </Button>
          )}
          {notice.kind === 'rebuild' && (
            <Button size="sm" icon={<Hammer />} onClick={() => void runBuild().then(() => setNotice(null))}>
              Rebuild
            </Button>
          )}
        </div>
      )}
      <Button variant="primary" icon={<Play />} loading={busy} disabled={!benchmarkId || invalid || running} onClick={() => void start()} data-testid="evolve-start">
        {running ? 'Running' : 'Start evolution'}
        {!running && (
          <span className={s.hintGap}>
            <KeyHint keys={formatCombo('Mod+Enter')} />
          </span>
        )}
      </Button>
      {!benchmarkId && !running && <p className={s.note}>Pick or build a benchmark first.</p>}
    </div>
  )
}

export function Setup() {
  return (
    <div className={s.setup} data-testid="evolve-setup">
      <div className={s.setupScroll}>
        <BenchmarkBuilder />
        <SearchConfig />
      </div>
      <StartBar />
    </div>
  )
}

