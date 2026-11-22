import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Code2, Dna, FilePlus2, Hammer, LocateFixed, Pause, Play, Replace, Save, Square, X, Zap } from 'lucide-react'
import { useEffect } from 'react'
import { navigate } from 'wouter/use-browser-location'
import { registerCommands, type Command } from '../../../lib/commands'
import { actionCpp, actionNewTab, openReplace, openSave } from './actions'
import { attachRunning, burst, cancelRun, runBuild, runStart, stopRun, togglePause } from './follow'
import { candidateRows, isTerminal, stepCandidate } from './model'
import { useEvolve, useEvolveUi } from './store'
import { toast } from '../../../ds'

const on = () => useEvolveUi.getState().open
const live = () => {
  const d = useEvolve.getState().detail
  return on() && d != null && !isTerminal(d.state)
}
const ev = () => useEvolve.getState()

function stepList(delta: 1 | -1): void {
  const { detail, listView, selected } = ev()
  const next = stepCandidate(candidateRows(detail, listView), selected, detail?.champion?.id ?? null, delta)
  if (next != null) ev().select(next)
}

function stepSample(delta: number): void {
  const n = ev().detail?.n_samples ?? 0
  if (n > 0) ev().setSample(Math.min(n - 1, Math.max(0, ev().sample + delta)))
}

export async function startFromPalette(): Promise<void> {
  const r = await runStart(null)
  if (!r.ok) toast.error(r.text)
}

/** Palette commands and hotkeys of the Evolve tool (group "Evolve"). Keys act only while the Evolve view is open. */
export function useEvolveCommands(): void {
  useEffect(() => {
    const section = { hotkeyScope: 'section:vision' } as const
    const cmds: Command[] = [
      { id: 'evolve.toggle', title: 'Vision: switch between Graph and Evolve', group: 'Evolve', icon: <Dna />, hotkey: 'E', ...section, run: () => useEvolveUi.getState().toggle() },
      { id: 'evolve.go', title: 'Go to Evolve', group: 'Evolve', icon: <Dna />, keywords: ['evolution', 'cgp', 'genetic'], run: () => { navigate('/vision'); useEvolveUi.getState().setOpen(true) } },
      { id: 'evolve.build', title: 'Evolve: build benchmark', group: 'Evolve', icon: <Hammer />, hotkey: 'Shift+B', ...section, when: on, run: () => void runBuild() },
      { id: 'evolve.start', title: 'Evolve: start evolution', group: 'Evolve', icon: <Play />, hotkey: 'Mod+Enter', ...section, when: on, run: () => void startFromPalette() },
      { id: 'evolve.pause', title: 'Evolve: pause or resume', group: 'Evolve', icon: <Pause />, hotkey: 'P', ...section, when: live, run: () => void togglePause() },
      { id: 'evolve.stop', title: 'Evolve: stop and keep the partial result', group: 'Evolve', icon: <Square />, hotkey: 'X', ...section, when: live, run: () => void stopRun() },
      { id: 'evolve.burst', title: 'Evolve: mutation burst', group: 'Evolve', icon: <Zap />, hotkey: 'U', ...section, when: live, run: () => void burst() },
      { id: 'evolve.cancel', title: 'Evolve: hard cancel', group: 'Evolve', icon: <X />, when: live, run: () => void cancelRun() },
      { id: 'evolve.follow', title: 'Evolve: follow the running evolution', group: 'Evolve', icon: <LocateFixed />, when: on, run: () => void attachRunning().then((id) => !id && toast('No evolution on the server')) },
      { id: 'evolve.next', title: 'Evolve: next candidate', group: 'Evolve', icon: <ArrowDown />, hotkey: 'J', ...section, when: on, run: () => stepList(1) },
      { id: 'evolve.prev', title: 'Evolve: previous candidate', group: 'Evolve', icon: <ArrowUp />, hotkey: 'K', ...section, when: on, run: () => stepList(-1) },
      { id: 'evolve.champion', title: 'Evolve: follow the champion', group: 'Evolve', icon: <LocateFixed />, hotkey: 'G', ...section, when: on, run: () => ev().select(null) },
      { id: 'evolve.sample.next', title: 'Evolve: next preview sample', group: 'Evolve', icon: <ChevronRight />, hotkey: '.', ...section, when: on, run: () => stepSample(1) },
      { id: 'evolve.sample.prev', title: 'Evolve: previous preview sample', group: 'Evolve', icon: <ChevronLeft />, hotkey: ',', ...section, when: on, run: () => stepSample(-1) },
      { id: 'evolve.newtab', title: 'Evolve: open candidate as new Vision tab', group: 'Evolve', icon: <FilePlus2 />, hotkey: 'T', ...section, when: on, run: () => void actionNewTab() },
      { id: 'evolve.replace', title: 'Evolve: replace a Vision tab with the candidate…', group: 'Evolve', icon: <Replace />, when: on, run: openReplace },
      { id: 'evolve.cpp', title: 'Evolve: download candidate as C++', group: 'Evolve', icon: <Code2 />, hotkey: 'Shift+C', ...section, when: on, run: () => void actionCpp() },
      { id: 'evolve.save', title: 'Evolve: save candidate as pipeline…', group: 'Evolve', icon: <Save />, hotkey: 'Shift+S', ...section, when: on, run: openSave },
    ]
    return registerCommands(cmds)
  }, [])
}
