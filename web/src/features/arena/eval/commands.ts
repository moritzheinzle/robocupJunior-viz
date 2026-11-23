import { registerCommand } from '../../../lib/commands'
import { loadLastReplay, startEval, stopActiveEval } from './evalApi'
import { useEvalUi } from './evalStore'

/** Palette commands of the eval drawer (registered while the Arena is mounted). Returns the disposer. */
export function registerEvalCommands(wrap: (fn: () => void) => () => void = (fn) => fn): () => void {
  const section = { hotkeyScope: 'section:arena' } as const
  const offs = [
    registerCommand({ id: 'eval.toggle', title: 'Toggle eval drawer', group: 'Arena', hotkey: 'E', ...section, run: wrap(() => useEvalUi.getState().toggle()) }),
    registerCommand({
      id: 'eval.run',
      title: 'Run evaluation',
      group: 'Arena',
      run: wrap(() => {
        useEvalUi.getState().setOpen(true)
        void startEval()
      }),
    }),
    registerCommand({ id: 'eval.stop', title: 'Stop evaluation', group: 'Arena', run: () => void stopActiveEval() }),
    registerCommand({ id: 'eval.replay', title: 'Load last eval replay', group: 'Arena', run: () => void loadLastReplay() }),
  ]
  return () => offs.forEach((o) => o())
}
