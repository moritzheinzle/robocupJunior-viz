import { Camera, Download, FolderOpen, Maximize, Plus, Rocket } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'wouter'
import { Button, IconButton, KeyHint, NumberField, Select } from '../../ds'
import { captureVictim, useDatasets } from '../data/api'
import { exportCpp, useEditor, useSources } from './api'
import { canvasApi, useCanvasUi } from './canvasUi'
import { usePresetsDialog } from './PresetsDialog'
import { deployToRobot, findGraphModelPath } from './pipelineBridge'
import { ModeSwitch } from './evolve/EvolveScreen'
import s from './Vision.module.css'

function SourcePicker() {
  const tab = useEditor((e) => e.tab)
  const { data: sources = [] } = useSources()
  const { data: datasets = [] } = useDatasets()
  if (!tab) return null
  const kind = tab.source.kind
  // Every source can be picked: choosing one never connects the robot or starts the Live API. The state is in the label and the
  // reason with the next step is under the preview.
  const options = sources.map((o) => ({ value: o.key, label: o.state === 'live' ? o.label : `${o.label} (${o.state})`, disabled: false }))
  if (!options.some((o) => o.value === kind)) options.push({ value: kind, label: kind, disabled: true })
  const set = (src: { kind: string; dataset?: string | null; sample: number }) => void useEditor.getState().setSource(src)
  return (
    <>
      <Select size="sm" aria-label="Source" className={s.sourceSelect} value={kind} options={options} onChange={(v) => set({ kind: v, dataset: tab.source.dataset, sample: tab.source.sample })} />
      {kind === 'studio' && (
        <Button size="sm" icon={<Camera />} onClick={() => void captureVictim()} data-testid="vision-next-victim">
          Next victim
          <KeyHint keys="N" />
        </Button>
      )}
      {kind === 'dataset' && (
        <>
          <Select
            size="sm"
            aria-label="Source dataset"
            className={s.sourceSelect}
            value={tab.source.dataset ?? ''}
            placeholder="Dataset…"
            options={datasets.map((d) => ({ value: d.name, label: d.name }))}
            onChange={(v) => set({ kind, dataset: v, sample: 0 })}
          />
          <NumberField size="sm" aria-label="Source sample" className={s.sampleField} value={tab.source.sample} min={0} step={1} onChange={() => {}} onCommit={(v) => set({ kind, dataset: tab.source.dataset, sample: v })} />
        </>
      )}
    </>
  )
}

export function Toolbar() {
  const tabId = useEditor((e) => e.tabId)
  const graph = useEditor((e) => e.graph)
  const [deploying, setDeploying] = useState(false)
  const [deployRunId, setDeployRunId] = useState<string | null>(null)

  const onDeploy = async () => {
    if (!tabId) return
    setDeploying(true)
    const model = findGraphModelPath(graph)
    const res = await deployToRobot({
      targets: model ? ['model', 'vision'] : ['vision'],
      model,
      tab: tabId,
    })
    setDeploying(false)
    if (res.ok && res.job?.run_id) setDeployRunId(res.job.run_id)
  }

  return (
    <div className={s.toolbar} data-testid="vision-toolbar">
      <ModeSwitch />
      <Button size="sm" icon={<Plus />} onClick={() => useCanvasUi.getState().setPicker(true, null)} data-testid="vision-add">
        Add node
      </Button>
      <SourcePicker />
      <div className={s.spacer} />
      <IconButton size="sm" label="Fit view" keys="F" icon={<Maximize />} onClick={() => canvasApi.fit()} />
      <Button size="sm" icon={<FolderOpen />} onClick={() => usePresetsDialog.getState().set(true)} data-testid="vision-presets">
        Presets
      </Button>
      <Button size="sm" icon={<Download />} disabled={!tabId} onClick={() => tabId && void exportCpp(tabId)} data-testid="vision-export">
        C++
      </Button>
      <Button size="sm" icon={<Rocket />} loading={deploying} disabled={!tabId} onClick={() => void onDeploy()} data-testid="vision-deploy">
        Deploy
      </Button>
      {deployRunId && (
        <Link href={`/runs/${deployRunId}`} data-testid="vision-deploy-run" style={{ fontSize: 'var(--text-xs)' }}>
          Run
        </Link>
      )}
    </div>
  )
}
