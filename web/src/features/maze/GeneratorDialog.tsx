import { useMutation } from '@tanstack/react-query'
import { Dices } from 'lucide-react'
import { useState } from 'react'
import { Badge, Button, Dialog, IconButton, PropRow, Section, Slider, Switch, Tabs, toast, cx } from '../../ds'
import { useScope } from '../../lib/hotkeys'
import { generateMaze } from './api'
import { guardDiscard } from './actions'
import { GEN_SECTIONS, defaultParams, genSpec, randomSeed, type GenGroup, type GenKey, type GenParams } from './generatorFields'
import { MiniMaze } from './MiniMaze'
import { levelList } from './edit'
import { groupIssues } from './focus'
import { useMaze } from './store'
import { useMazeUi } from './ui'
import type { IssueDto, MazeDoc } from './types'
import s from './GeneratorDialog.module.css'

const TABS: { value: GenGroup; label: string }[] = [
  { value: 'basic', label: 'Basic' },
  { value: 'advanced', label: 'Advanced' },
  { value: 'victims', label: 'Victims' },
]

function GenField({ k, label, params, set }: { k: GenKey; label: string; params: GenParams; set: (k: GenKey, v: number | boolean) => void }) {
  const spec = genSpec(k)
  if (!spec) return null
  const value = params[k]
  const modified = spec.default !== undefined && value !== spec.default
  return (
    <PropRow label={label} modified={modified} onReset={() => set(k, spec.default as number | boolean)}>
      {spec.kind === 'boolean' ? (
        <Switch aria-label={label} checked={Boolean(value)} onChange={(v) => set(k, v)} />
      ) : spec.min != null && spec.max != null ? (
        <Slider aria-label={label} value={Number(value)} min={spec.min} max={spec.max} step={spec.step} unit={spec.unit} onChange={(v) => set(k, v)} />
      ) : null}
    </PropRow>
  )
}

export function GeneratorDialog() {
  const open = useMazeUi((u) => u.generatorOpen)
  const setOpen = useMazeUi((u) => u.setGeneratorOpen)
  useScope('dialog', open)
  const [params, setParams] = useState<GenParams>(() => defaultParams())
  const [tab, setTab] = useState<GenGroup>('basic')
  const [preview, setPreview] = useState<{ doc: MazeDoc; issues: IssueDto[] } | null>(null)
  const [floor, setFloor] = useState(0)

  const set = (k: GenKey, v: number | boolean) => setParams((p) => ({ ...p, [k]: v }))
  const gen = useMutation({
    mutationFn: (load: boolean) => generateMaze(params, load),
    onError: (e) => toast.error(`Generate failed: ${(e as Error).message}`),
  })
  const doPreview = () =>
    gen.mutate(false, {
      onSuccess: (r) => {
        setPreview({ doc: r.doc, issues: r.issues })
        setFloor(0)
      },
    })
  const openInEditor = () => {
    if (!preview) return
    guardDiscard('The generated maze', () => {
      useMaze.getState().load(preview.doc, { applied: false, saved: false })
      setOpen(false)
    })
  }
  const generateAndLoad = () =>
    guardDiscard('The generated maze', () =>
      gen.mutate(true, {
        onSuccess: (r) => {
          useMaze.getState().load(r.doc, { applied: true, saved: false, rev: r.rev })
          setOpen(false)
          toast.success('Generated and loaded into the arena')
        },
      }),
    )

  const g = preview ? groupIssues(preview.issues) : null
  const levels = preview ? levelList(preview.doc) : []
  const busy = gen.isPending

  return (
    <Dialog
      open={open}
      onOpenChange={setOpen}
      title="Generate maze"
      width={940}
      footer={
        <>
          <Button onClick={() => setOpen(false)}>Close</Button>
          <Button onClick={doPreview} loading={busy && gen.variables === false} disabled={busy} data-testid="gen-preview">
            Generate preview
          </Button>
          <Button onClick={openInEditor} disabled={!preview || busy} data-testid="gen-open">
            Open in editor
          </Button>
          <Button variant="primary" onClick={generateAndLoad} loading={busy && gen.variables === true} disabled={busy} data-testid="gen-load">
            Generate &amp; load
          </Button>
        </>
      }
    >
      <div className={s.body}>
        <div className={s.form}>
          <Tabs value={tab} onChange={(v) => setTab(v as GenGroup)} items={TABS} className={s.tabs} />
          <div className={s.fields} data-testid="gen-form">
            {tab === 'basic' && (
              <PropRow label="Seed">
                <div className={s.seed}>
                  <input
                    className={cx(s.seedInput, 'tnum')}
                    aria-label="Seed"
                    inputMode="numeric"
                    value={params.seed}
                    onChange={(e) => {
                      const n = parseInt(e.target.value, 10)
                      set('seed', Number.isFinite(n) ? n : 0)
                    }}
                  />
                  <IconButton variant="default" size="sm" label="Random seed" icon={<Dices />} onClick={() => set('seed', randomSeed())} data-testid="gen-dice" />
                </div>
              </PropRow>
            )}
            {GEN_SECTIONS.filter((sec) => sec.group === tab).map((sec) => (
              <Section key={sec.title} title={sec.title}>
                {sec.fields.filter((f) => !f.when || params[f.when]).map((f) => (
                  <GenField key={f.key} k={f.key} label={f.label} params={params} set={set} />
                ))}
              </Section>
            ))}
          </div>
        </div>
        <div className={s.side}>
          <div className={s.preview}>
            {preview ? <MiniMaze doc={preview.doc} level={floor} label="Generated maze preview" /> : <p className={s.empty}>Generate a preview to see the maze here before it replaces anything.</p>}
          </div>
          <div className={s.meta} data-testid="gen-meta">
            {preview && g ? (
              <>
                <span className="tnum">
                  {preview.doc.cols} x {preview.doc.rows}, {preview.doc.victims.length} victims
                </span>
                <Badge variant={g.errors.length ? 'danger' : 'outline'}>{g.errors.length} errors</Badge>
                <Badge variant="outline">{g.warnings.length} warnings</Badge>
                {levels.length > 1 &&
                  levels.map((l) => (
                    <button key={l} type="button" className={cx(s.floor, floor === l && s.floorOn)} onClick={() => setFloor(l)} aria-pressed={floor === l}>
                      F{l}
                    </button>
                  ))}
              </>
            ) : (
              <span className={s.hint}>Same seed and settings give the same maze.</span>
            )}
          </div>
        </div>
      </div>
    </Dialog>
  )
}
