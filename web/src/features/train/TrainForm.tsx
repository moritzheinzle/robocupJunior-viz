import { useState } from 'react'
import { getPath, patchSettings, useSettings } from '../../api/queries/settings'
import { NumberField, PropRow, Section, Switch } from '../../ds'
import { useSchemaField } from '../../lib/useSchemaField'
import { SettingField } from '../arena/SettingField'
import { useDatasets } from '../data/api'
import { SegmentField, SelectRow } from '../data/fields'
import { PresetBar } from '../data/presets'
import { applyTrainPreset, deleteTrainPreset, saveTrainPreset, useArchs, useTrainPresets } from './api'
import s from './Train.module.css'

/** A schema-bound number box (commit on Enter/blur). `precision` for small learning rates. */
function NumRow({ path, label, hint, precision }: { path: string; label: string; hint?: string; precision?: number }) {
  const spec = useSchemaField(path)
  const { data: settings } = useSettings()
  const [draft, setDraft] = useState<number | null>(null)
  if (!spec) return <PropRow label={label}>unknown setting {path}</PropRow>
  const value = draft ?? Number(getPath(settings, path) ?? spec.default ?? 0)
  const commit = (v: number) => {
    setDraft(v)
    void patchSettings(path, v).finally(() => setDraft(null))
  }
  return (
    <PropRow label={label} hint={hint}>
      <NumberField size="sm" aria-label={label} value={value} min={spec.min} max={spec.max} step={spec.step} precision={precision} unit={spec.unit} onChange={setDraft} onCommit={commit} />
    </PropRow>
  )
}

function OutputRow() {
  const { data: settings } = useSettings()
  const auto = Boolean(getPath(settings, 'train.auto_name'))
  const out = String(getPath(settings, 'train.out_onnx') ?? '')
  const [draft, setDraft] = useState<string | null>(null)
  const commit = () => {
    if (draft != null && draft !== out) void patchSettings('train.out_onnx', draft)
    setDraft(null)
  }
  return (
    <>
      <PropRow label="Auto name" hint="models/<arch>_<size>_<prep>.onnx">
        <Switch aria-label="Auto name" checked={auto} onChange={(v) => void patchSettings('train.auto_name', v)} />
      </PropRow>
      <PropRow label="Output" hint="ONNX path under models/">
        <input
          className={s.textInput}
          aria-label="Output ONNX path"
          value={draft ?? out}
          disabled={auto}
          maxLength={256}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => e.key === 'Enter' && commit()}
        />
      </PropRow>
    </>
  )
}

/** Left column of the Train tab: preset bar and the `train` settings form. */
export function TrainForm() {
  const { data: datasets = [] } = useDatasets()
  const { data: archs = [] } = useArchs()
  const { data: presets = [] } = useTrainPresets()
  const { data: settings } = useSettings()
  const dataset = String(getPath(settings, 'train.dataset') ?? '')
  const arch = String(getPath(settings, 'train.arch') ?? '')
  const known = datasets.some((d) => d.name === dataset)
  return (
    <div className={s.formCol} data-testid="train-form">
      <Section title="Preset" card>
        <PresetBar items={presets.map((name) => ({ name }))} onApply={(n) => void applyTrainPreset(n)} onDelete={(n) => void deleteTrainPreset(n)} onSave={saveTrainPreset} />
      </Section>
      <Section title="Data" card>
        <SelectRow
          label="Dataset"
          value={dataset}
          options={[...(known || !dataset ? [] : [{ value: dataset, label: `${dataset} (missing)` }]), ...datasets.map((d) => ({ value: d.name, label: `${d.name} (${d.count})` }))]}
          onChange={(v) => void patchSettings('train.dataset', v)}
        />
        <SegmentField path="train.input_size" label="Input size" options={{ '32': '32 px', '64': '64 px' }} />
        <SegmentField path="train.preprocess" label="Preprocess" options={{ gray: 'Grayscale', otsu: 'Otsu' }} />
      </Section>
      <Section title="Model" card>
        <SelectRow label="Architecture" value={arch} options={archs.map((a) => ({ value: a.key, label: a.label }))} onChange={(v) => void patchSettings('train.arch', v)} />
      </Section>
      <Section title="Optimisation" card>
        <NumRow path="train.epochs" label="Epochs" />
        <NumRow path="train.batch_size" label="Batch size" />
        <NumRow path="train.lr" label="Learning rate" precision={5} />
        <NumRow path="train.patience" label="Early stop" hint="0 = off" />
        <SettingField path="train.class_weighted" label="Class weights" hint="Balance rare classes" />
      </Section>
      <Section title="Augmentation" card collapsible defaultOpen>
        <SettingField path="train.augment" label="Augment" />
        <SettingField path="train.real_cam_aug" label="Camera realism" hint="Skew, tilt, blur, gamma" />
      </Section>
      <Section title="Output" card collapsible defaultOpen={false}>
        <OutputRow />
      </Section>
    </div>
  )
}
