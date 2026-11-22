import { Save, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Badge, Button, ConfirmDialog, IconButton, Select } from '../../ds'
import s from './Data.module.css'

export interface PresetItem {
  name: string
  builtin?: boolean
  note?: string
}

/** Save-as row: a name input and a Save button (Enter saves too). */
function SaveAs({ onSave, placeholder = 'Preset name' }: { onSave: (name: string) => Promise<boolean>; placeholder?: string }) {
  const [name, setName] = useState('')
  const save = async () => {
    const n = name.trim()
    if (n && (await onSave(n))) setName('')
  }
  return (
    <div className={s.saveAs}>
      <input
        className={s.textInput}
        aria-label="Preset name"
        placeholder={placeholder}
        value={name}
        maxLength={64}
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => e.key === 'Enter' && void save()}
      />
      <Button size="sm" icon={<Save />} disabled={!name.trim()} onClick={() => void save()}>
        Save
      </Button>
    </div>
  )
}

/** Studio presets: a list (click to apply, trash to delete) plus a save-as row. */
export function PresetList({ items, onApply, onDelete, onSave, empty }: { items: PresetItem[]; onApply: (name: string) => void; onDelete: (name: string) => void; onSave: (name: string) => Promise<boolean>; empty: string }) {
  const [confirm, setConfirm] = useState<string | null>(null)
  return (
    <div className={s.presets}>
      {items.length === 0 ? (
        <div className={s.muted}>{empty}</div>
      ) : (
        <ul className={s.presetList} data-testid="preset-list">
          {items.map((p) => (
            <li key={p.name} className={s.presetRow}>
              <button type="button" className={s.presetApply} onClick={() => onApply(p.name)} title="Apply preset">
                {p.name}
                {p.builtin && <Badge variant="outline">built-in</Badge>}
              </button>
              {!p.builtin && <IconButton size="sm" label={`Delete preset ${p.name}`} icon={<Trash2 />} onClick={() => setConfirm(p.name)} />}
            </li>
          ))}
        </ul>
      )}
      <SaveAs onSave={onSave} />
      <ConfirmDialog
        open={confirm != null}
        onOpenChange={(o) => !o && setConfirm(null)}
        title="Delete preset?"
        description={`"${confirm}" will be removed.`}
        confirmLabel="Delete"
        destructive
        onConfirm={() => {
          if (confirm) onDelete(confirm)
          setConfirm(null)
        }}
      />
    </div>
  )
}

/** Generate preset picker: choosing a preset applies it; save-as and delete sit next to it. */
export function PresetBar({ items, onApply, onDelete, onSave }: { items: PresetItem[]; onApply: (name: string) => void; onDelete: (name: string) => void; onSave: (name: string) => Promise<boolean> }) {
  const [last, setLast] = useState('')
  const [confirm, setConfirm] = useState(false)
  const current = items.find((p) => p.name === last)
  return (
    <div className={s.presetBar}>
      <div className={s.presetPick}>
        <Select
          size="sm"
          className={s.fullSelect}
          aria-label="Preset"
          placeholder="Apply a preset…"
          value={last}
          options={items.map((p) => ({ value: p.name, label: p.builtin ? `${p.name} (built-in)` : p.name }))}
          onChange={(v) => {
            setLast(v)
            onApply(v)
          }}
        />
        <IconButton size="sm" label="Delete preset" icon={<Trash2 />} disabled={!current || current.builtin} onClick={() => setConfirm(true)} />
      </div>
      <SaveAs onSave={onSave} placeholder="Save current as…" />
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Delete preset?"
        description={`"${last}" will be removed.`}
        confirmLabel="Delete"
        destructive
        onConfirm={() => {
          onDelete(last)
          setLast('')
          setConfirm(false)
        }}
      />
    </div>
  )
}
