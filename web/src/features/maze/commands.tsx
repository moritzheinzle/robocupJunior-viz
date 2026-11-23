import { Box, FilePlus, FolderOpen, Redo2, Save, ShieldCheck, Sparkles, Undo2, Maximize } from 'lucide-react'
import { useEffect } from 'react'
import { navigate } from 'wouter/use-browser-location'
import { registerCommand, registerCommands, type Command } from '../../lib/commands'
import { isEditableTarget } from '../../lib/hotkeys'
import { useMazeList } from './api'
import { applyToArena, defaultSavePath, guardDiscard, newBlankMaze, openMazeFile, saveMaze, validateNow } from './actions'
import { levelList } from './edit'
import { TOOLS } from './Toolbar'
import { SURFACES } from './ToolOptions'
import { selectDoc, useMaze } from './store'
import { FIT_EVENT, useMazeUi } from './ui'

const st = () => useMaze.getState()
const loaded = () => !!st().hist
const canEdit = () => loaded() && !isEditableTarget(document.activeElement)
const section = { hotkeyScope: 'section:maze', group: 'Maze', when: loaded } as const

function deleteSelection(): void {
  const { selection, dispatch } = st()
  if (selection.victim) dispatch({ type: 'removeVictim', id: selection.victim })
  else if (selection.tiles.length) dispatch({ type: 'clearTiles', level: selection.level, cells: selection.tiles })
}

function stepLevel(dir: 1 | -1): void {
  const doc = selectDoc(st())
  if (!doc) return
  const levels = levelList(doc)
  const i = levels.indexOf(st().level)
  const next = levels[Math.min(levels.length - 1, Math.max(0, i + dir))]
  if (next !== st().level) st().setLevel(next)
}

/** Commands that work from every section (mounted once in the shell): generate, open a maze, new blank maze. Each switches to the Maze section first. */
export function MazeCommands(): null {
  const { data } = useMazeList(true)
  const key = (data?.mazes ?? []).map((m) => m.path).join('\u0000')
  useEffect(() => {
    const go = () => navigate('/maze')
    const offs = [
      registerCommand({ id: 'maze.generate', title: 'Generate maze…', group: 'Maze', hotkey: 'G', hotkeyScope: 'section:maze', icon: <Sparkles />, run: () => (go(), useMazeUi.getState().setGeneratorOpen(true)) }),
      registerCommand({ id: 'maze.open', title: 'Open maze…', group: 'Maze', icon: <FolderOpen />, run: () => (go(), useMazeUi.getState().setOpenMenu(true)) }),
      registerCommand({ id: 'maze.new', title: 'New blank maze', group: 'Maze', icon: <FilePlus />, run: () => (go(), newBlankMaze()) }),
      ...(data?.mazes ?? [])
        .filter((m) => !m.error)
        .map((m) =>
          registerCommand({
            id: `maze.open.${m.path}`,
            title: `Open maze: ${m.name}`,
            group: 'Maze',
            icon: <FolderOpen />,
            keywords: ['load', 'maze', m.path],
            run: () => (go(), guardDiscard(`Opening ${m.name}`, () => void openMazeFile(m.path))),
          }),
        ),
    ]
    return () => offs.forEach((o) => o())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return null
}

/** Maze section commands + hotkeys (scope `section:maze`); also listed in the palette under "Maze". */
export function registerMazeCommands(): () => void {
  const tools: Command[] = TOOLS.map((t) => ({
    id: `maze.tool.${t.tool}`,
    title: `Tool: ${t.label}`,
    group: 'Maze',
    hotkey: t.key,
    hotkeyScope: 'section:maze',
    icon: t.icon,
    when: loaded,
    run: () => st().setTool(t.tool),
  }))
  const surfaces: Command[] = SURFACES.map((x, i) => ({
    id: `maze.surface.${x.value}`,
    title: `Paint surface: ${x.label}`,
    ...section,
    hotkey: `Alt+${i + 1}`,
    run: () => {
      st().setSurface(x.value)
      st().setTool('paint')
    },
  }))
  const offs = [
    registerCommands(tools),
    registerCommands(surfaces),
    registerCommand({ id: 'maze.undo', title: 'Undo', ...section, hotkey: 'Mod+Z', icon: <Undo2 />, when: canEdit, run: () => st().undo() }),
    registerCommand({ id: 'maze.redo', title: 'Redo', ...section, hotkey: ['Mod+Shift+Z', 'Mod+Y'], icon: <Redo2 />, when: canEdit, run: () => st().redo() }),
    registerCommand({ id: 'maze.validate', title: 'Validate maze', ...section, hotkey: 'Shift+V', icon: <ShieldCheck />, run: () => void validateNow() }),
    registerCommand({ id: 'maze.apply', title: 'Apply maze to 3D', ...section, hotkey: 'Mod+Enter', icon: <Box />, run: () => void applyToArena() }),
    registerCommand({
      id: 'maze.save', title: 'Save maze to the maze folder', ...section, hotkey: 'Mod+S', icon: <Save />,
      run: () => {
        const d = selectDoc(st())
        if (d) void saveMaze(defaultSavePath(d))
      },
    }),
    registerCommand({ id: 'maze.saveas', title: 'Save maze as…', ...section, run: () => useMazeUi.getState().setSaveAsOpen(true) }),
    registerCommand({ id: 'maze.fit', title: 'Fit maze to view', ...section, hotkey: '0', icon: <Maximize />, run: () => window.dispatchEvent(new Event(FIT_EVENT)) }),
    registerCommand({ id: 'maze.level.up', title: 'Floor up', ...section, hotkey: 'PageUp', run: () => stepLevel(1) }),
    registerCommand({ id: 'maze.level.down', title: 'Floor down', ...section, hotkey: 'PageDown', run: () => stepLevel(-1) }),
    registerCommand({ id: 'maze.level.add', title: 'Add floor', ...section, run: () => st().dispatch({ type: 'addLevel' }) }),
    registerCommand({ id: 'maze.delete', title: 'Delete selection', ...section, hotkey: ['Delete', 'Backspace'], run: deleteSelection }),
    registerCommand({
      id: 'maze.deselect', title: 'Clear selection', ...section, hotkey: 'Escape',
      run: () => (st().selection.tiles.length || st().selection.victim ? st().select({ level: st().level, tiles: [], victim: null }) : st().setTool('select')),
    }),
  ]
  return () => offs.forEach((o) => o())
}
