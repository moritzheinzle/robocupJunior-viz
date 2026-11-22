import { useState, type ReactNode } from 'react'
import { PropRow, Select, Slider, Switch } from '../../ds'
import { getPath, patchLive, patchSettings, useSettings } from '../../api/queries/settings'
import { useSchemaField } from '../../lib/useSchemaField'

export interface SettingFieldProps {
  /** Dotted settings path, e.g. `arena.drive.manual_speed`. Range, step, unit and labels come from the OpenAPI schema. */
  path: string
  label: ReactNode
  hint?: ReactNode
  /** Display unit override (the schema unit by default). */
  unit?: string
  disabled?: boolean
}

/**
 * One settings control, chosen by the schema type: Slider + NumberField, Switch or Select.
 * While dragging, the value lives in local state and is streamed as a coalesced WS `patch`; on commit it is
 * persisted through `PATCH /api/settings`. The reset button restores the schema default.
 */
export function SettingField({ path, label, hint, unit, disabled }: SettingFieldProps) {
  const spec = useSchemaField(path)
  const { data: settings } = useSettings()
  const [draft, setDraft] = useState<unknown>(null)
  if (!spec) return <PropRow label={label}>unknown setting {path}</PropRow>

  const saved = getPath(settings, path)
  const value = draft ?? saved ?? spec.default
  const modified = spec.default !== undefined && saved !== undefined && saved !== spec.default

  const live = (v: unknown) => {
    setDraft(v)
    patchLive(path, v)
  }
  const commit = (v: unknown) => {
    setDraft(v)
    void patchSettings(path, v).finally(() => setDraft(null))
  }

  let control: ReactNode
  if (spec.kind === 'boolean') {
    control = <Switch aria-label={typeof label === 'string' ? label : path} checked={Boolean(value)} onChange={commit} disabled={disabled} />
  } else if (spec.kind === 'enum') {
    control = (
      <Select
        size="sm"
        aria-label={typeof label === 'string' ? label : path}
        value={String(value)}
        options={spec.options ?? []}
        onChange={(v) => commit(spec.numeric ? Number(v) : v)}
        disabled={disabled}
      />
    )
  } else if (spec.min != null && spec.max != null) {
    control = (
      <Slider
        aria-label={typeof label === 'string' ? label : path}
        value={Number(value)}
        min={spec.min}
        max={spec.max}
        step={spec.step}
        unit={unit ?? spec.unit}
        onChange={live}
        onCommit={commit}
        disabled={disabled}
      />
    )
  } else {
    control = <span>{String(value)}</span>
  }

  return (
    <PropRow label={label} hint={hint} modified={modified} onReset={() => commit(spec.default)}>
      {control}
    </PropRow>
  )
}
