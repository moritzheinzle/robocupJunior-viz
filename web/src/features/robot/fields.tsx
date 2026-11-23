import { useState } from 'react'
import { getPath, useSettings } from '../../api/queries/settings'
import { NumberField, PropRow, Select, Switch } from '../../ds'
import { useSchemaField } from '../../lib/useSchemaField'
import { patchRobotSettings } from './api'
import s from './Robot.module.css'

/** Nest `a.b.c` = v under `robot`: the paths here are `robot.*`, the patch body already sits under `robot`. */
function nest(path: string, value: unknown): Record<string, unknown> {
  return path
    .replace(/^robot\./, '')
    .split('.')
    .reduceRight<unknown>((acc, p) => ({ [p]: acc }), value) as Record<string, unknown>
}

/** One `robot.*` setting row (number, enum or switch by the schema). The save error, if any, shows under the row. */
export function RobotField({ path, label, hint, disabled }: { path: string; label: string; hint?: string; disabled?: boolean }) {
  const spec = useSchemaField(path)
  const { data: settings } = useSettings()
  const [draft, setDraft] = useState<number | null>(null)
  const [err, setErr] = useState('')
  if (!spec) return <PropRow label={label}>unknown setting {path}</PropRow>
  const saved = getPath(settings, path) ?? spec.default
  const save = async (v: unknown) => {
    const r = await patchRobotSettings(nest(path, v))
    setErr(r.ok ? '' : r.message)
    setDraft(null)
  }
  let control
  if (spec.kind === 'boolean') control = <Switch aria-label={label} checked={Boolean(saved)} onChange={(v) => void save(v)} disabled={disabled} />
  else if (spec.kind === 'enum')
    control = <Select size="sm" aria-label={label} value={String(saved)} options={spec.options ?? []} onChange={(v) => void save(spec.numeric ? Number(v) : v)} disabled={disabled} />
  else
    control = (
      <NumberField size="sm" aria-label={label} value={draft ?? Number(saved)} min={spec.min} max={spec.max} step={spec.step} unit={spec.unit} disabled={disabled} onChange={setDraft} onCommit={(v) => void save(v)} />
    )
  return (
    <>
      <PropRow label={label} hint={hint}>
        {control}
      </PropRow>
      {err && (
        <div className={s.fieldErr} role="alert">
          {err}
        </div>
      )}
    </>
  )
}
