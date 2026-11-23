import { Camera, Copy, Download, EyeOff, FolderOpen, Maximize, MousePointerSquareDashed, Plus, ScanEye, Trash2, X } from 'lucide-react'
import { useEffect } from 'react'
import { navigate } from 'wouter/use-browser-location'
import { isEditableTarget } from '../../lib/hotkeys'
import { registerCommand, registerCommands, type Command } from '../../lib/commands'
import { captureVictim } from '../data/api'
import { exportCpp, useCatalog, useEditor, usePresets, useSources } from './api'
import { addCatalogNode } from './AddNodeDialog'
import { canvasApi, useCanvasUi } from './canvasUi'
import { applyPreset, usePresetsDialog } from './PresetsDialog'
import { newTab } from './TabsBar'
import { useEvolveCommands } from './evolve/commands'
import { useEvolveUi } from './evolve/store'

/** Graph commands only act on the node graph view, not while the Evolve tool is shown. */
const open = () => useEditor.getState().tabId != null && !useEvolveUi.getState().open
const typing = () => isEditableTarget(document.activeElement)
const ed = () => useEditor.getState()

/** Palette commands and hotkeys (group "Vision"), mounted once in the shell. Keys only act while the Vision section is open. */
export function VisionCommands(): null {
  useEvolveCommands()
  useEffect(() => {
    const section = { hotkeyScope: 'section:vision' } as const
    const guard = { when: open, ...section } as const
    const cmds: Command[] = [
      { id: 'vision.add', title: 'Add node…', group: 'Vision', icon: <Plus />, hotkey: 'A', ...guard, run: () => useCanvasUi.getState().setPicker(true, canvasApi.lastPointer()) },
      {
        id: 'vision.delete',
        title: 'Delete selection',
        group: 'Vision',
        icon: <Trash2 />,
        hotkey: ['Delete', 'Backspace'],
        hotkeyScope: 'section:vision',
        when: open,
        run: () => {
          const links = useCanvasUi.getState().edgeSel
          if (links.length) {
            ed().removeLinks(links)
            useCanvasUi.getState().setEdgeSel([])
          }
          ed().removeSelection()
        },
      },
      { id: 'vision.duplicate', title: 'Duplicate selected nodes', group: 'Vision', icon: <Copy />, hotkey: 'Mod+D', hotkeyScope: 'section:vision', when: () => open() && !typing(), run: () => ed().duplicateSelection() },
      { id: 'vision.bypass', title: 'Toggle bypass of selected nodes', group: 'Vision', icon: <EyeOff />, hotkey: 'B', ...guard, run: () => ed().toggleBypass() },
      {
        id: 'vision.inspect',
        title: 'Inspect selected node in the output preview',
        group: 'Vision',
        icon: <ScanEye />,
        hotkey: 'I',
        ...guard,
        run: () => {
          const sel = ed().selection
          if (sel.length === 1) ed().setInspect(ed().inspect === sel[0] ? null : sel[0])
        },
      },
      { id: 'vision.selectAll', title: 'Select all nodes', group: 'Vision', icon: <MousePointerSquareDashed />, hotkey: 'Mod+A', hotkeyScope: 'section:vision', when: () => open() && !typing(), run: () => ed().select(ed().graph.nodes.map((n) => n.id)) },
      {
        id: 'vision.nextVictim',
        title: 'Capture the next victim view (studio source)',
        group: 'Vision',
        icon: <Camera />,
        hotkey: 'N',
        hotkeyScope: 'section:vision',
        when: () => open() && !typing() && useEditor.getState().tab?.source.kind === 'studio',
        run: () => void captureVictim(),
      },
      { id: 'vision.fit', title: 'Fit graph in view', group: 'Vision', icon: <Maximize />, hotkey: 'F', ...guard, run: () => canvasApi.fit() },
      { id: 'vision.presets', title: 'Presets: load or save…', group: 'Vision', icon: <FolderOpen />, hotkey: 'Mod+O', hotkeyScope: 'section:vision', when: open, run: () => usePresetsDialog.getState().set(true) },
      { id: 'vision.export', title: 'Export C++', group: 'Vision', icon: <Download />, when: open, run: () => void exportCpp(ed().tabId!) },
      { id: 'vision.tab.new', title: 'New tab', group: 'Vision', icon: <Plus />, hotkey: 'Shift+N', ...section, run: () => void newTab() },
      { id: 'vision.tab.clone', title: 'Duplicate tab', group: 'Vision', icon: <Copy />, when: open, run: () => void newTab({ clone_from: ed().tabId! }) },
      { id: 'vision.goto', title: 'Go to Vision', group: 'Vision', icon: <ScanEye />, run: () => navigate('/vision') },
      { id: 'vision.dismiss', title: 'Dismiss server errors', group: 'Vision', icon: <X />, when: () => ed().errors.length > 0, run: () => ed().dismissErrors() },
    ]
    return registerCommands(cmds)
  }, [])

  const { data: catalog = [] } = useCatalog()
  useEffect(() => {
    const offs = catalog.map((n) =>
      registerCommand({ id: `vision.add.${n.op}`, title: `Add node: ${n.label}`, group: 'Vision', keywords: ['node', n.op, n.category], when: open, run: () => addCatalogNode(n) }),
    )
    return () => offs.forEach((o) => o())
  }, [catalog])

  const { data: presets = [] } = usePresets()
  const pKey = presets.map((p) => `${p.kind}:${p.name}`).join('\u0000')
  useEffect(() => {
    const offs = presets.map((p) =>
      registerCommand({
        id: `vision.preset.${p.kind}.${p.name}`,
        title: `Load preset: ${p.name}`,
        group: 'Vision',
        keywords: ['preset', 'pipeline', p.kind],
        when: open,
        run: () => void applyPreset(p.kind === 'builtin' ? { builtin: p.index! } : { file: p.name }, p.name),
      }),
    )
    return () => offs.forEach((o) => o())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pKey])

  const { data: sources = [] } = useSources()
  const sKey = sources.map((x) => `${x.key}:${x.available}`).join('\u0000')
  useEffect(() => {
    const offs = sources
      .filter((x) => x.available && x.key !== 'dataset')
      .map((x) =>
        registerCommand({
          id: `vision.source.${x.key}`,
          title: `Source: ${x.label}`,
          group: 'Vision',
          keywords: ['source', 'camera', 'input'],
          when: open,
          run: () => void ed().setSource({ kind: x.key, sample: 0 }),
        }),
      )
    return () => offs.forEach((o) => o())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sKey])
  return null
}
