import { BrickWall, Cone, Eraser, Flag, LocateFixed, MousePointer2, PaintBucket, Redo2, Smile, TrendingUp, Undo2 } from 'lucide-react'
import type { ReactNode } from 'react'
import { IconButton } from '../../ds'
import { formatCombo } from '../../lib/hotkeys'
import { selectCanRedo, selectCanUndo, useMaze, type Tool } from './store'
import s from './Toolbar.module.css'

export const TOOLS: { tool: Tool; label: string; key: string; icon: ReactNode }[] = [
  { tool: 'select', label: 'Select', key: 'V', icon: <MousePointer2 /> },
  { tool: 'wall', label: 'Walls', key: 'W', icon: <BrickWall /> },
  { tool: 'paint', label: 'Paint tiles', key: 'P', icon: <PaintBucket /> },
  { tool: 'victim', label: 'Victims', key: 'I', icon: <Smile /> },
  { tool: 'start', label: 'Start tile', key: 'S', icon: <LocateFixed /> },
  { tool: 'checkpoint', label: 'Checkpoint (silver)', key: 'C', icon: <Flag /> },
  { tool: 'ramp', label: 'Ramp', key: 'R', icon: <TrendingUp /> },
  { tool: 'feature', label: 'Obstacles, bumps, debris, hazard', key: 'O', icon: <Cone /> },
  { tool: 'erase', label: 'Erase tiles', key: 'E', icon: <Eraser /> },
]

/** Vertical tool palette with hotkeys, undo/redo at the bottom. */
export function Toolbar() {
  const tool = useMaze((m) => m.tool)
  const setTool = useMaze((m) => m.setTool)
  const canUndo = useMaze(selectCanUndo)
  const canRedo = useMaze(selectCanRedo)
  return (
    <nav className={s.bar} aria-label="Maze tools" data-testid="maze-tools">
      {TOOLS.map((t) => (
        <IconButton
          key={t.tool}
          label={t.label}
          keys={t.key}
          icon={t.icon}
          active={tool === t.tool}
          onClick={() => setTool(t.tool)}
          data-testid={`tool-${t.tool}`}
          variant="default"
        />
      ))}
      <div className={s.gap} />
      <IconButton label="Undo" keys={formatCombo("Mod+Z")} icon={<Undo2 />} disabled={!canUndo} onClick={() => useMaze.getState().undo()} data-testid="maze-undo" />
      <IconButton label="Redo" keys={formatCombo("Mod+Shift+Z")} icon={<Redo2 />} disabled={!canRedo} onClick={() => useMaze.getState().redo()} data-testid="maze-redo" />
    </nav>
  )
}
