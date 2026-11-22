import { Brain, Dices, FlaskConical, Play, Square } from 'lucide-react'
import { useEffect } from 'react'
import { Redirect, useRoute } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { Tabs } from '../../ds'
import { registerCommand, registerCommands } from '../../lib/commands'
import { api } from '../../api/client'
import { useTrainPresets, applyTrainPreset } from './api'
import { pickRandom, TesterTab } from './Tester'
import { runEvaluate } from './TesterEval'
import { TrainTab } from './Train'
import { runTraining, useTrain } from './store'
import { useTester } from './testerStore'
import s from './Train.module.css'

export const TRAIN_TABS = [
  { value: 'train', label: 'Train' },
  { value: 'tester', label: 'Tester' },
] as const
type Tab = (typeof TRAIN_TABS)[number]['value']
const isTab = (t: string | undefined): t is Tab => TRAIN_TABS.some((x) => x.value === t)

const onTab = (tab: Tab) => () => location.pathname === `/train/${tab}`

/** Palette commands (group "Train"), mounted once in the shell. */
export function TrainCommands(): null {
  useEffect(() => {
    const section = { hotkeyScope: 'section:train' } as const
    return registerCommands([
      { id: 'train.start', title: 'Start training with current settings', group: 'Train', icon: <Play />, hotkey: 'Mod+Enter', ...section, when: onTab('train'), run: () => void runTraining() },
      {
        id: 'train.cancel',
        title: 'Cancel training',
        group: 'Train',
        icon: <Square />,
        run: () => {
          const id = useTrain.getState().jobId
          if (id) void api.POST('/api/jobs/{job_id}/cancel', { params: { path: { job_id: id } } })
        },
      },
      { id: 'train.go.train', title: 'Go to Train', group: 'Train', icon: <Brain />, run: () => navigate('/train/train') },
      { id: 'train.go.tester', title: 'Go to ONNX Tester', group: 'Train', icon: <FlaskConical />, run: () => navigate('/train/tester') },
      { id: 'tester.random', title: 'Tester: random sample', group: 'Train', icon: <Dices />, hotkey: 'R', ...section, when: onTab('tester'), run: () => void pickRandom() },
      { id: 'tester.evaluate', title: 'Tester: evaluate model on dataset', group: 'Train', icon: <Play />, run: () => { navigate('/train/tester'); void runEvaluate() } },
      { id: 'tester.reset', title: 'Tester: reset perturbation', group: 'Train', run: () => useTester.getState().set({ perturb: { noise: 0, brightness: 0, rotation: 0, blur: 0, hflip: false } }) },
    ])
  }, [])
  const { data: presets = [] } = useTrainPresets()
  const key = presets.join('\u0000')
  useEffect(() => {
    const offs = presets.map((n) => registerCommand({ id: `train.preset.${n}`, title: `Apply training preset: ${n}`, group: 'Train', keywords: ['preset', 'train'], run: () => void applyTrainPreset(n) }))
    return () => offs.forEach((o) => o())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return null
}


export function TrainScreen() {
  const [, params] = useRoute<{ tab?: string }>('/train/:tab')
  const tab = params?.tab
  if (!isTab(tab)) return <Redirect to="/train/train" replace />
  return (
    <div className={s.screen}>
      <Tabs value={tab} onChange={(v) => navigate(`/train/${v}`)} items={TRAIN_TABS.map((t) => ({ value: t.value, label: t.label }))} className={s.tabs} />
      <div className={s.tabBody}>{tab === 'train' ? <TrainTab /> : <TesterTab />}</div>
    </div>
  )
}
