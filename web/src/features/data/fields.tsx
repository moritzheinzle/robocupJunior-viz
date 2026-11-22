import { useState, type ReactNode } from 'react'
import { Dices } from 'lucide-react'
import { IconButton, NumberField, PropRow, Segmented, Select, type SegmentedOption } from '../../ds'
import { getPath, patchSettings, useSettings } from '../../api/queries/settings'
import { useSchemaField } from '../../lib/useSchemaField'
import s from './Data.module.css'

/** A schema-driven enum shown as segments (few options, e.g. image size 32 | 64 or output format). */
export function SegmentField({ path, label, hint, options }: { path: string; label: ReactNode; hint?: ReactNode; options?: Record<string, ReactNode> }) {
  const spec = useSchemaField(path)
  const { data: settings } = useSettings()
  if (!spec?.options) return <PropRow label={label}>unknown setting {path}</PropRow>
  const value = String(getPath(settings, path) ?? spec.default)
  const opts: SegmentedOption<string>[] = spec.options.map((o) => ({ value: o.value, label: options?.[o.value] ?? o.label }))
  return (
    <PropRow label={label} hint={hint}>
      <Segmented size="sm" aria-label={typeof label === 'string' ? label : path} value={value} options={opts} onChange={(v) => void patchSettings(path, spec.numeric ? Number(v) : v)} />
    </PropRow>
  )
}

/** A schema-driven integer with a plain number input (samples, seed) and an optional dice button. */
export function IntField({ path, label, hint, dice }: { path: string; label: ReactNode; hint?: ReactNode; dice?: boolean }) {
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
      <NumberField
        size="sm"
        aria-label={typeof label === 'string' ? label : path}
        value={value}
        min={spec.min}
        max={spec.max}
        step={spec.step}
        onChange={setDraft}
        onCommit={commit}
      />
      {dice && (
        <IconButton
          size="sm"
          label="Random seed"
          icon={<Dices />}
          className={s.dice}
          onClick={() => commit(Math.floor(Math.random() * (spec.max ?? 2 ** 31 - 1)))}
        />
      )}
    </PropRow>
  )
}

/** A schema-driven enum as a full-width select (labels from the schema; `options` replaces them, e.g. ROI scripts). */
export function EnumRow({ path, label, hint, options, disabled }: { path: string; label: ReactNode; hint?: ReactNode; options?: { value: string; label: string }[]; disabled?: boolean }) {
  const spec = useSchemaField(path)
  const { data: settings } = useSettings()
  if (!spec) return <PropRow label={label}>unknown setting {path}</PropRow>
  const value = String(getPath(settings, path) ?? spec.default)
  return (
    <SelectRow
      label={label}
      hint={hint}
      value={value}
      disabled={disabled}
      options={options ?? spec.options ?? []}
      onChange={(v) => void patchSettings(path, spec.numeric ? Number(v) : v)}
    />
  )
}

/** A select with explicit options (e.g. targets or datasets, which are not in the schema). */
export function SelectRow({ label, hint, value, options, onChange, disabled }: { label: ReactNode; hint?: ReactNode; value: string; options: { value: string; label: string }[]; onChange: (v: string) => void; disabled?: boolean }) {
  return (
    <PropRow label={label} hint={hint}>
      <Select size="sm" className={s.fullSelect} aria-label={typeof label === 'string' ? label : undefined} value={value} options={options} onChange={onChange} disabled={disabled} />
    </PropRow>
  )
}
