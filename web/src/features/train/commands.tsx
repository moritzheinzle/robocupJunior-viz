import { Brain, Dices, FlaskConical, Play, Sparkles, Square } from 'lucide-react'
import { useEffect } from 'react'
import { navigate } from 'wouter/use-browser-location'
import { registerCommand, registerCommands } from '../../lib/commands'
import { api } from '../../api/client'
import { useTrainPresets, applyTrainPreset } from './api'
import { pickRandom } from './Tester'
import { runEvaluate } from './TesterEval'
import { runTraining, useTrain } from './store'
import { useTester } from './testerStore'

export const TRAIN_TABS = [
  { value: 'train', label: 'Train' },
  { value: 'tester', label: 'Tester' },
  { value: 'wizard', label: 'Wizard' },
] as const
export type Tab = (typeof TRAIN_TABS)[number]['value']
export const isTab = (t: string | undefined): t is Tab => TRAIN_TABS.some((x) => x.value === t)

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
      { id: 'train.go.wizard', title: 'Go to Train wizard', group: 'Train', icon: <Sparkles />, run: () => navigate('/train/wizard') },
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
