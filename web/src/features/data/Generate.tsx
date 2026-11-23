import { useQuery } from '@tanstack/react-query'
import { ArrowRight, Play, X } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'wouter'
import { api } from '../../api/client'
import { getPath, patchSettings, useSettings } from '../../api/queries/settings'
import { useCancelJob } from '../../api/queries/jobs'
import { Badge, Button, Card, Progress, PropRow, Section, Segmented, Select } from '../../ds'
import { formatPercent } from '../../lib/format'
import { SettingField } from '../arena/SettingField'
import { isActive, useJobs, type JobInfo } from '../jobs/jobs'
import { applyGenPresetByName, deleteGenPreset, saveGenPreset, useDatasets, useGenPresets, useRoiScripts } from './api'
import { EnumRow, IntField, SegmentField } from './fields'
import { classCount, classCountsFromMetrics, datasetName, outDirFor, samplesPerClass } from './model'
import { PresetBar } from './presets'
import { SmileyStyle } from './StudioInspector'
import { runGeneration, useData } from './store'
import s from './Data.module.css'

const MODES = {
  fast2d: { label: 'Fast 2D', blurb: 'Draws smileys and fakes in 2D. Seconds for thousands of samples, no GL.' },
  pbr3d: { label: '3D PBR', blurb: 'Renders each sample in the 3D arena through the fisheye camera and the ROI pipeline.' },
} as const
type Mode = keyof typeof MODES

const NEW = '__new'

/** Output dataset: pick an existing one or name a new one (always `datasets/<name>`). */
function OutputRow() {
  const { data: settings } = useSettings()
  const { data: datasets = [] } = useDatasets()
  const outDir = String(getPath(settings, 'data.generate.out_dir') ?? '')
  const name = datasetName(outDir)
  const exists = datasets.some((d) => d.name === name)
  const [creating, setCreating] = useState(false)
  const [draft, setDraft] = useState<string | null>(null)
  const showInput = creating || !exists
  const commit = () => {
    if (draft != null) void patchSettings('data.generate.out_dir', outDirFor(draft))
    setDraft(null)
  }
  return (
    <>
      <PropRow label="Dataset" hint="Output folder">
        <Select
          size="sm"
          className={s.fullSelect}
          aria-label="Dataset"
          value={showInput ? NEW : name}
          options={[...datasets.map((d) => ({ value: d.name, label: `${d.name} (${d.count})` })), { value: NEW, label: 'New dataset…' }]}
          onChange={(v) => {
            if (v === NEW) setCreating(true)
            else {
              setCreating(false)
              void patchSettings('data.generate.out_dir', `datasets/${v}`)
            }
          }}
        />
      </PropRow>
      {showInput && (
        <PropRow label="Name" hint={outDirFor(draft ?? name)}>
          <input
            className={s.textInput}
            aria-label="New dataset name"
            value={draft ?? name}
            maxLength={64}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commit}
            onKeyDown={(e) => e.key === 'Enter' && commit()}
          />
        </PropRow>
      )}
    </>
  )
}

function RoiScriptRow() {
  const { data } = useRoiScripts()
  const { data: settings } = useSettings()
  const scripts = data?.scripts ?? []
  const active = getPath(settings, 'data.generate.roi_script') === 'active'
  const hint = active ? (
    data?.active_tab ? (
      <span data-testid="roi-active-tab">
        Uses a snapshot of Vision tab <b>{data.active_tab_name}</b> taken at start. <Link href={`/vision/${data.active_tab}`}>Open in Vision</Link>
      </span>
    ) : (
      <span data-testid="roi-active-tab">No active Vision tab. <Link href="/vision">Open Vision</Link></span>
    )
  ) : undefined
  return <EnumRow path="data.generate.roi_script" label="ROI script" hint={hint} options={scripts.map((r) => ({ value: r.id, label: r.label }))} />
}

function Form({ mode }: { mode: Mode }) {
  const { data: presets = [] } = useGenPresets()
  return (
    <div className={s.formCol}>
      <Segmented<Mode>
        aria-label="Generation mode"
        className={s.fullSeg}
        value={mode}
        onChange={(v) => void patchSettings('data.generate.mode', v)}
        options={(Object.keys(MODES) as Mode[]).map((m) => ({ value: m, label: MODES[m].label }))}
      />
      <p className={s.modeBlurb} data-testid="mode-blurb">
        {MODES[mode].blurb}
      </p>

      <Section title="Preset" card>
        <PresetBar
          items={presets.map((p) => ({ name: p.name, builtin: p.builtin }))}
          onApply={(n) => void applyGenPresetByName(n)}
          onDelete={(n) => void deleteGenPreset(n)}
          onSave={saveGenPreset}
        />
      </Section>

      <Section title="Output" card>
        <OutputRow />
        <SettingField path="data.generate.append" label="Append" hint="Add to the dataset" />
        <EnumRow path="data.generate.classes_preset" label="Classes" />
        <SettingField path="data.generate.group_unknown" label="Group fakes" hint="Into one “unknown”" />
        <SegmentField path="data.generate.size" label="Size" options={{ '32': '32', '48': '48', '64': '64', '96': '96', '128': '128' }} />
        <SegmentField path="data.generate.format" label="Format" />
        <IntField path="data.generate.samples" label="Samples" />
        <IntField path="data.generate.max_fps" label="Max FPS" />
        <IntField path="data.generate.seed" label="Seed" dice />
      </Section>

      {mode === 'fast2d' ? (
        <>
          <Section title="Style" card collapsible defaultOpen>
            <SmileyStyle />
            <SettingField path="data.generate.persp_deg" label="Perspective" />
            <SettingField path="data.generate.white_outside" label="White outside" />
            <SettingField path="data.generate.fake_white_ratio" label="Fake white" />
          </Section>
          <Section title="Camera realism" card collapsible defaultOpen={false}>
            <SettingField path="data.generate.noise_max" label="Noise max" />
            <SettingField path="data.generate.blur_prob" label="Blur chance" />
            <SettingField path="data.generate.jpeg_min" label="JPEG min" />
            <SettingField path="data.generate.gain_min" label="Gain min" />
            <SettingField path="data.generate.gain_max" label="Gain max" />
            <SettingField path="data.generate.rim_pad_min" label="Rim pad min" />
            <SettingField path="data.generate.rim_pad_max" label="Rim pad max" />
          </Section>
        </>
      ) : (
        <>
          <Section title="3D PBR & ROI" card collapsible defaultOpen>
            <p className={s.note} data-testid="studio-note">
              Pose, lighting, noise and smiley style come from the <Link href="/data/studio">Studio</Link> tab.
            </p>
            <EnumRow path="data.generate.category" label="Victims" />
            <SettingField path="data.generate.studio_3tile" label="3-tile studio" />
            <SettingField path="data.generate.vary_image" label="Vary image" />
            <SettingField path="data.generate.include_wall_fakes" label="Wall fakes" />
            <EnumRow path="data.generate.roi_mode" label="ROI mode" />
            <RoiScriptRow />
            <EnumRow path="data.generate.difficulty" label="Difficulty" />
            <SettingField path="data.generate.save_fp" label="Save false positives" />
          </Section>
          <Section title="Style & Advanced ROI" card collapsible defaultOpen={false}>
            <SmileyStyle />
            <SettingField path="data.generate.iou_min" label="Min IoU" />
            <SettingField path="data.generate.roi_pad_px" label="ROI pad" />
            <IntField path="data.generate.curriculum_seed" label="Curriculum seed" />
          </Section>
        </>
      )}
    </div>
  )
}

function useFollowedJob(): JobInfo | null {
  const jobs = useJobs()
  const id = useData((d) => d.genJobId)
  return jobs.find((j) => j.id === id) ?? jobs.find((j) => j.kind.startsWith('dataset.') && isActive(j)) ?? null
}

/** Run result: the preview atlas, class counts and links. */
function Result({ job, name }: { job: JobInfo; name: string }) {
  const runId = job.run_id
  const { data: rows } = useQuery({
    queryKey: ['data', 'run-metrics', runId],
    enabled: !!runId,
    queryFn: async () => {
      const { data } = await api.GET('/api/runs/{run_id}/metrics', { params: { path: { run_id: runId! } } })
      return data?.metrics ?? []
    },
  })
  const counts = classCountsFromMetrics(rows ?? [])
  const total = counts.reduce((a, c) => a + c.count, 0)
  return (
    <Card className={s.result} data-testid="gen-result">
      <div className={s.resultHead}>
        <span className={s.resultTitle}>{name}</span>
        <Badge variant="outline">{total} samples</Badge>
      </div>
      {runId && <img className={s.preview} data-testid="gen-preview" alt={`Preview of ${name}`} src={`/api/runs/${runId}/artifacts/preview.png`} />}
      {counts.length > 0 && (
        <ul className={s.counts} data-testid="gen-counts">
          {counts.map((c) => (
            <li key={c.label}>
              <span>{c.label}</span>
              <span className="tnum">{c.count}</span>
            </li>
          ))}
        </ul>
      )}
      <div className={s.resultLinks}>
        <Link href={`/data/explore?dataset=${encodeURIComponent(name)}`} className={s.link}>
          Open in Explore <ArrowRight size={12} />
        </Link>
        {runId && (
          <Link href={`/runs/${runId}`} className={s.link}>
            Open run <ArrowRight size={12} />
          </Link>
        )}
      </div>
    </Card>
  )
}

function Summary({ mode }: { mode: Mode }) {
  const { data: settings } = useSettings()
  const { data: datasets = [] } = useDatasets()
  const cancel = useCancelJob()
  const job = useFollowedJob()
  const genName = useData((d) => d.genName)
  const g = settings?.data.generate
  if (!g) return null
  const classes = classCount(g.classes_preset, g.group_unknown)
  const per = samplesPerClass(g.samples, g.classes_preset, g.group_unknown)
  const name = datasetName(g.out_dir)
  const existing = datasets.find((d) => d.name === name)
  const active = job != null && isActive(job)
  const finished = job != null && job.state === 'succeeded'
  return (
    <aside className={s.summary} data-testid="gen-summary">
      <Card className={s.summaryCard}>
        <h3 className={s.summaryTitle}>Summary</h3>
        <dl className={s.facts}>
          <dt>Mode</dt>
          <dd>{MODES[mode].label}</dd>
          <dt>Classes</dt>
          <dd className="tnum">{classes}</dd>
          <dt>Samples</dt>
          <dd className="tnum" data-testid="gen-estimate">
            {g.samples} · ≈ {per} per class
          </dd>
          <dt>Image</dt>
          <dd>
            {g.size} px, {g.format === 'otsu' ? 'Otsu BW' : 'grayscale'}
          </dd>
          <dt>Output</dt>
          <dd className={s.mono} data-testid="gen-output">
            {g.out_dir}
          </dd>
          <dt>Existing</dt>
          <dd>{existing ? (g.append ? `Appends to ${existing.count} samples` : `Replaces ${existing.count} samples`) : 'New dataset'}</dd>
        </dl>
        {mode === 'pbr3d' && (
          <p className={s.note} data-testid="uses-studio">
            Uses Studio variance (pose, lighting, noise).
          </p>
        )}
        {active ? (
          <div className={s.progress} data-testid="gen-progress">
            <Progress value={job.state === 'running' ? job.progress : null} label="Generation progress" />
            <div className={s.progressRow}>
              <span className={s.muted}>{job.progress_text || 'Waiting…'}</span>
              <span className="tnum">{job.progress != null ? formatPercent(job.progress) : ''}</span>
            </div>
            <Button size="md" icon={<X />} onClick={() => cancel.mutate(job.id)} disabled={cancel.isPending} data-testid="gen-cancel">
              Cancel
            </Button>
          </div>
        ) : (
          <Button variant="primary" size="md" icon={<Play />} className={s.generate} onClick={() => void runGeneration()} data-testid="gen-start">
            Generate
          </Button>
        )}
        {job && !active && job.state !== 'succeeded' && (
          <p className={s.error} data-testid="gen-error">
            {job.state === 'failed' ? (job.error ?? 'Generation failed') : 'Generation cancelled. The dataset is unchanged.'}
          </p>
        )}
      </Card>
      {finished && job && <Result job={job} name={genName ?? name} />}
    </aside>
  )
}

/** Generate tab: the two-column form and the sticky summary with the run. */
export function Generate() {
  const { data: settings } = useSettings()
  const mode = (settings?.data.generate.mode ?? 'fast2d') as Mode
  return (
    <div className={s.generate2} data-testid="generate-tab">
      <Form mode={mode} />
      <Summary mode={mode} />
    </div>
  )
}
