import { Copy, EyeOff, Trash2, X } from 'lucide-react'
import { useState } from 'react'
import { Button, Badge, IconButton, PropRow, Section, Select, Slider, Switch } from '../../ds'
import { useCatalog, useEditor } from './api'
import {
  coerceNumber,
  paramLabel,
  paramViews,
  setBypass,
  setTitle,
  sliderRange,
  type GNode,
  type NodeInfo,
  type ParamView,
} from './model'
import s from './Vision.module.css'

function TextParam({ view, onCommit }: { view: ParamView; onCommit: (v: string) => void }) {
  const value = String(view.value ?? '')
  const [draft, setDraft] = useState<string | null>(null)
  const done = () => {
    if (draft != null && draft !== value) onCommit(draft)
    setDraft(null)
  }
  return (
    <input
      className={s.textInput}
      aria-label={paramLabel(view.key, view.spec)}
      value={draft ?? value}
      spellCheck={false}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={done}
      onKeyDown={(e) => e.key === 'Enter' && done()}
    />
  )
}

/** One schema-driven control. Values are only written when the user edits them; shown values are never clamped. */
function ParamField({ node, view, info }: { node: GNode; view: ParamView; info: NodeInfo }) {
  const ed = useEditor.getState
  const { key, spec, value } = view
  const label = paramLabel(key, spec)
  const def = info.default_params[key]
  const modified = def !== undefined && JSON.stringify(def) !== JSON.stringify(value)
  let control: React.ReactNode
  if (spec.type === 'bool') {
    control = <Switch aria-label={label} checked={Boolean(value)} onChange={(v) => ed().paramSet(node.id, key, v)} />
  } else if (spec.type === 'enum') {
    const opts = spec.options.map((o) => ({ value: String(o.value), label: o.label }))
    const known = opts.some((o) => o.value === String(value))
    if (!known) opts.unshift({ value: String(value), label: `${String(value)} (not in list)` })
    control = (
      <Select
        size="sm"
        aria-label={label}
        value={String(value)}
        options={opts}
        onChange={(v) => ed().paramSet(node.id, key, spec.options.find((o) => String(o.value) === v)?.value ?? v)}
      />
    )
  } else if (spec.type === 'str') {
    control = <TextParam view={view} onCommit={(v) => ed().paramSet(node.id, key, v)} />
  } else {
    const r = sliderRange(spec)
    control = (
      <Slider
        aria-label={label}
        value={Number(value)}
        min={r.min}
        max={r.max}
        step={r.step}
        onChange={(v) => ed().paramLive(node.id, key, coerceNumber(spec, v))}
        onCommit={(v) => ed().paramCommit(node.id, key, coerceNumber(spec, v))}
      />
    )
  }
  let hint: React.ReactNode
  if (view.overridden) hint = <span title="A legacy key in this graph overrides the parameter. Editing it replaces that value.">value from legacy key</span>
  else if (view.outOfRange) hint = <span title="The saved value is outside the supported range. It is kept until you edit it.">outside {spec.min}–{spec.max}</span>
  return (
    <PropRow label={label} hint={hint} modified={modified} onReset={def === undefined ? undefined : () => ed().paramSet(node.id, key, def)}>
      {control}
    </PropRow>
  )
}

function NodeTitle({ node }: { node: GNode }) {
  const [draft, setDraft] = useState<string | null>(null)
  const title = node.title ?? node.op
  const done = () => {
    if (draft != null && draft.trim() && draft !== title) useEditor.getState().edit((g) => setTitle(g, node.id, draft.trim()))
    setDraft(null)
  }
  return (
    <input
      className={s.titleInput}
      aria-label="Node title"
      value={draft ?? title}
      maxLength={60}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={done}
      onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
    />
  )
}

function NodeInspector({ node }: { node: GNode }) {
  const { data: catalog } = useCatalog()
  const effective = useEditor((e) => e.effective[String(node.id)])
  const inspected = useEditor((e) => e.inspect === node.id)
  const info = catalog?.find((n) => n.op === node.op)
  const views = paramViews(node, info, effective)
  const specced = new Set(Object.keys(info?.params_spec ?? {}))
  const legacy = Object.entries(node.params).filter(([k]) => !specced.has(k))
  const ed = useEditor.getState
  return (
    <>
      <Section
        title={info?.label ?? node.op}
        actions={
          <>
            <IconButton size="sm" label="Duplicate" keys="Mod+D" icon={<Copy />} onClick={() => ed().duplicateSelection()} />
            <IconButton size="sm" label="Delete" keys="Delete" variant="danger" icon={<Trash2 />} onClick={() => ed().removeSelection()} />
          </>
        }
      >
        <PropRow label="Title">
          <NodeTitle node={node} />
        </PropRow>
        <PropRow label="Bypass" hint="pass the first input through">
          <Switch aria-label="Bypass" checked={!!node.bypass} onChange={(v) => ed().edit((g) => setBypass(g, new Set([node.id]), v))} />
        </PropRow>
        <PropRow label="Inspect" hint="show in output preview">
          <Switch aria-label="Inspect" checked={inspected} onChange={(v) => ed().setInspect(v ? node.id : null)} />
        </PropRow>
      </Section>
      {views.length > 0 && (
        <Section title="Parameters">
          {views.map((v) => (
            <ParamField key={v.key} node={node} view={v} info={info!} />
          ))}
        </Section>
      )}
      {legacy.length > 0 && (
        <Section title="Other values" collapsible defaultOpen={false} actions={<Badge>{legacy.length}</Badge>}>
          <div className={s.legacy}>
            {legacy.map(([k, v]) => (
              <div key={k} className={s.legacyRow}>
                <span>{k}</span>
                <span className="tnum">{JSON.stringify(v)}</span>
              </div>
            ))}
            <p className={s.note}>Saved in this graph and used when it runs. Not editable here.</p>
          </div>
        </Section>
      )}
      {!info && <p className={s.note}>Unknown node type {node.op}.</p>}
    </>
  )
}

/** Right-panel inspector: the selected node's parameters, or a hint (and the last rejected edit) when none is selected. */
export function Inspector() {
  const graph = useEditor((e) => e.graph)
  const selection = useEditor((e) => e.selection)
  const errors = useEditor((e) => e.errors)
  const node = selection.length === 1 ? graph.nodes.find((n) => n.id === selection[0]) : undefined
  return (
    <div className={s.inspector} data-testid="vision-inspector">
      {errors.length > 0 && (
        <div className={s.errors} role="alert" data-testid="vision-errors">
          <div className={s.errorsHead}>
            <span>Server rejected the edit</span>
            <IconButton size="sm" label="Dismiss" icon={<X />} onClick={() => useEditor.getState().dismissErrors()} />
          </div>
          <ul>
            {errors.slice(0, 8).map((e, i) => (
              <li key={i}>{e}</li>
            ))}
            {errors.length > 8 && <li>and {errors.length - 8} more</li>}
          </ul>
        </div>
      )}
      {node ? (
        <NodeInspector key={node.id} node={node} />
      ) : (
        <div className={s.emptyInspector}>
          {selection.length > 1 ? (
            <>
              <p>{selection.length} nodes selected</p>
              <Button size="sm" icon={<Copy />} onClick={() => useEditor.getState().duplicateSelection()}>
                Duplicate
              </Button>
              <Button size="sm" icon={<EyeOff />} onClick={() => useEditor.getState().toggleBypass()}>
                Toggle bypass
              </Button>
              <Button size="sm" variant="danger" icon={<Trash2 />} onClick={() => useEditor.getState().removeSelection()}>
                Delete
              </Button>
            </>
          ) : (
            <p>Select a node to edit its parameters. Press A to add one.</p>
          )}
        </div>
      )}
    </div>
  )
}
