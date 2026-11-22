import { useState } from 'react'
import { create } from 'zustand'
import { Button, ConfirmDialog, Dialog, toast } from '../../ds'
import { queryClient } from '../../api/queryClient'
import { loadPreset, presetsQuery, savePreset, usePresets, useEditor } from './api'
import { cleanPresetName } from './presets'
import s from './Vision.module.css'

export const usePresetsDialog = create<{ open: boolean; set: (o: boolean) => void }>((set) => ({ open: false, set: (open) => set({ open }) }))

/** Load a built-in preset or a saved pipeline into the open tab. Replaces its graph, so non-empty graphs ask first. */
export async function applyPreset(which: { builtin: number } | { file: string }, label: string): Promise<void> {
  const ed = useEditor.getState()
  const tab = ed.tabId
  if (!tab) return
  await ed.flush()
  const d = await loadPreset(tab, which)
  if (d && useEditor.getState().tabId === tab) {
    useEditor.getState().open(d)
    toast(`Loaded ${label}`)
  }
}

export function PresetsDialog() {
  const open = usePresetsDialog((p) => p.open)
  const { data: presets = [] } = usePresets()
  const nodes = useEditor((e) => e.graph.nodes.length)
  const [name, setName] = useState('')
  const [replace, setReplace] = useState<{ which: { builtin: number } | { file: string }; label: string } | null>(null)
  const [overwrite, setOverwrite] = useState<string | null>(null)
  const files = presets.filter((p) => p.kind === 'file')
  const builtin = presets.filter((p) => p.kind === 'builtin')

  const request = (which: { builtin: number } | { file: string }, label: string) => {
    if (nodes > 0) setReplace({ which, label })
    else void applyPreset(which, label)
  }

  const save = async (clean: string) => {
    const tab = useEditor.getState().tabId
    if (!tab) return
    await useEditor.getState().flush()
    const path = await savePreset(tab, clean)
    if (path) {
      toast(`Saved ${path}`)
      setName('')
    }
  }

  const trySave = async () => {
    const clean = cleanPresetName(name)
    if (!clean) return
    // the list may be stale (another client saved meanwhile): ask the server right before deciding
    const fresh = await queryClient.fetchQuery({ ...presetsQuery, staleTime: 0 })
    if (fresh.some((p) => p.kind === 'file' && p.name.toLowerCase() === clean.toLowerCase())) setOverwrite(clean)
    else void save(clean)
  }

  return (
    <>
      <Dialog open={open} onOpenChange={usePresetsDialog.getState().set} title="Presets" width={480}>
        <div className={s.presetBody}>
          <div className={s.presetCols}>
            <div>
              <h3 className={s.presetHead}>Built-in</h3>
              <ul className={s.presetList} aria-label="Built-in presets">
                {builtin.map((p) => (
                  <li key={`b${p.index}`}>
                    <button type="button" className={s.presetItem} onClick={() => request({ builtin: p.index! }, p.name)}>
                      {p.name}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
            <div>
              <h3 className={s.presetHead}>Saved pipelines</h3>
              <ul className={s.presetList} aria-label="Saved pipelines" data-testid="preset-files">
                {files.length === 0 && <li className={s.note}>None yet</li>}
                {files.map((p) => (
                  <li key={`f${p.name}`}>
                    <button type="button" className={s.presetItem} onClick={() => request({ file: p.name }, p.name)}>
                      {p.name}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          </div>
          <div className={s.saveRow}>
            <input
              className={s.textInput}
              aria-label="Preset name"
              placeholder="Save this tab as…"
              value={name}
              maxLength={80}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && void trySave()}
            />
            <Button size="sm" variant="primary" disabled={!cleanPresetName(name)} onClick={() => void trySave()}>
              Save
            </Button>
          </div>
          <p className={s.note}>Saved to assets/vision_pipelines.</p>
        </div>
      </Dialog>
      <ConfirmDialog
        open={replace != null}
        onOpenChange={(o) => !o && setReplace(null)}
        title="Replace this tab's graph?"
        description={`Loading ${replace?.label ?? 'the preset'} replaces the ${nodes} nodes in this tab. Save the tab as a preset first to keep them.`}
        confirmLabel="Replace"
        onConfirm={() => {
          if (replace) void applyPreset(replace.which, replace.label)
          setReplace(null)
        }}
      />
      <ConfirmDialog
        open={overwrite != null}
        onOpenChange={(o) => !o && setOverwrite(null)}
        title="Overwrite existing preset?"
        description={`A pipeline named "${overwrite}" already exists in assets/vision_pipelines. Saving replaces its contents.`}
        confirmLabel="Overwrite"
        destructive
        onConfirm={() => {
          if (overwrite) void save(overwrite)
          setOverwrite(null)
        }}
      />
    </>
  )
}
