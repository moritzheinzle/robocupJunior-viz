import { Dna } from 'lucide-react'
import { Segmented } from '../../../ds'
import { useUi } from '../../../app/uiStore'
import { ActionsPanel } from './ActionsPanel'
import { Monitor } from './Monitor'
import { PreviewPanel } from './PreviewPanel'
import { Setup } from './Setup'
import { useEvolve, useEvolveUi } from './store'
import s from './Evolve.module.css'

type View = 'graph' | 'evolve'

/** Graph | Evolve switch; the Evolve side shows the running state so it is visible from the node graph too. */
export function ModeSwitch() {
  const open = useEvolveUi((u) => u.open)
  const tag = useEvolve((e) => {
    const d = e.detail
    return d && d.state !== 'finished' && d.state !== 'stopped' && d.state !== 'cancelled' && d.state !== 'failed' ? `${d.generation}/${d.max_generations}` : ''
  })
  return (
    <Segmented<View>
      size="sm"
      aria-label="Vision mode"
      value={open ? 'evolve' : 'graph'}
      onChange={(v) => useEvolveUi.getState().setOpen(v === 'evolve')}
      options={[
        { value: 'graph', label: 'Graph' },
        {
          value: 'evolve',
          icon: <Dna />,
          label: (
            <span data-testid="evolve-mode-label">
              Evolve{tag && <span className={s.modeTag}> {tag}</span>}
            </span>
          ),
        },
      ]}
    />
  )
}

/** The Evolve tool: setup on the left, live monitor in the middle, preview and candidate actions on the right. */
export function EvolveScreen() {
  const left = useUi((u) => u.leftPanel)
  const right = useUi((u) => u.rightPanel)
  return (
    <div className={s.evolve} data-testid="evolve" data-left={left || undefined} data-right={right || undefined}>
      {left && (
        <aside className={s.leftCol} aria-label="Evolution setup">
          <Setup />
        </aside>
      )}
      <main className={s.centerCol}>
        <Monitor />
      </main>
      {right && (
        <aside className={s.rightCol} aria-label="Preview and actions">
          <PreviewPanel />
          <ActionsPanel />
        </aside>
      )}
    </div>
  )
}
