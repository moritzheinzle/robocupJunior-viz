import { Minus, Plus } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { HeaderActions, StatusSlot } from '../../app/slots'
import { useUi } from '../../app/uiStore'
import { EmptyState, IconButton, Segmented, SplitPane, Switch } from '../../ds'
import { useViewportInput } from '../arena/useViewportInput'
import { StreamCanvas } from '../stream/StreamCanvas'
import { bindMazeEvents, syncFromServer } from './actions'
import { bindAutoApply } from './gridActions'
import { registerMazeCommands } from './commands'
import { levelList } from './edit'
import { groupIssues } from './focus'
import { GeneratorDialog } from './GeneratorDialog'
import { InspectorPanel } from './InspectorPanel'
import { MazeActions } from './MazeActions'
import { MazeCanvas } from './MazeCanvas'
import { selectDirty, selectDoc, selectUnsaved, useMaze } from './store'
import { TOOLS, Toolbar } from './Toolbar'
import { ToolOptions } from './ToolOptions'
import { useMazeUi } from './ui'
import { validateDoc } from './api'
import s from './Maze.module.css'

const VALIDATE_DEBOUNCE_MS = 300

/** Debounced server validation of every edit. Stale answers (the doc moved on) are dropped. */
function useValidation(): void {
  const doc = useMaze(selectDoc)
  useEffect(() => {
    if (!doc) return
    const ac = new AbortController()
    const t = setTimeout(() => {
      useMaze.getState().setValidating(true)
      validateDoc(doc, ac.signal)
        .then((issues) => {
          if (useMaze.getState().hist?.present === doc) useMaze.getState().setIssues(doc, issues)
        })
        .catch(() => {
          if (!ac.signal.aborted) useMaze.getState().setValidating(false)
        })
    }, VALIDATE_DEBOUNCE_MS)
    return () => {
      clearTimeout(t)
      ac.abort()
    }
  }, [doc])
}

function LevelBar() {
  const doc = useMaze(selectDoc)!
  const level = useMaze((m) => m.level)
  const setLevel = useMaze((m) => m.setLevel)
  const levels = levelList(doc)
  const top = levels[levels.length - 1]
  return (
    <div className={s.levels} data-testid="level-bar">
      <Segmented
        size="sm"
        aria-label="Floor"
        value={String(level)}
        onChange={(v) => setLevel(Number(v))}
        options={levels.map((l) => ({ value: String(l), label: `F${l}`, title: l === 0 ? 'Ground floor' : `Floor ${l}` }))}
      />
      <IconButton size="sm" variant="default" label="Add floor" icon={<Plus />} onClick={() => useMaze.getState().dispatch({ type: 'addLevel' })} data-testid="level-add" />
      {top > 0 && <IconButton size="sm" variant="default" label={`Remove floor ${top}`} icon={<Minus />} onClick={() => useMaze.getState().dispatch({ type: 'removeLevel', level: top })} />}
    </div>
  )
}

function Status() {
  const tool = useMaze((m) => m.tool)
  const hover = useMaze((m) => m.hover)
  const level = useMaze((m) => m.level)
  const issues = useMaze((m) => m.issues)
  const dirty = useMaze(selectDirty)
  const unsaved = useMaze(selectUnsaved)
  const auto = useMaze((m) => m.autoApply)
  const setAuto = useMaze((m) => m.setAutoApply)
  const g = groupIssues(issues)
  return (
    <>
      <span data-testid="maze-status-tool">{TOOLS.find((t) => t.tool === tool)?.label}</span>
      <span className="tnum" data-testid="maze-status-hover">
        {hover?.inside ? `F${level} · ${hover.col}, ${hover.row}` : `F${level} · –`}
      </span>
      <span className="tnum" data-testid="maze-status-issues">
        {g.errors.length} errors · {g.warnings.length} warnings
      </span>
      <span data-testid="maze-status-dirty">{dirty ? 'Not applied to 3D' : unsaved ? 'Unsaved' : 'In sync'}</span>
      <span data-testid="maze-auto-apply" data-on={auto ? '1' : '0'}>
        <Switch aria-label="Auto-apply to 3D" label="Auto-apply to 3D" checked={auto} onChange={setAuto} />
      </span>
    </>
  )
}

function Maze3DPreview() {
  const ref = useRef<HTMLDivElement>(null)
  useViewportInput(ref)
  return (
    <div ref={ref} className={s.preview3d} data-testid="maze-3d-preview">
      <StreamCanvas streamKey="arena.main" fit="cover" interactive className={s.previewCanvas} />
      <div className={s.previewHint}>Drag orbit · Right-drag pan · Scroll zoom</div>
    </div>
  )
}

export function Maze() {
  const doc = useMaze(selectDoc)
  const left = useUi((u) => u.leftPanel)
  const right = useUi((u) => u.rightPanel)
  const preview3d = useMazeUi((u) => u.preview3d)
  useValidation()
  useEffect(() => {
    void syncFromServer()
    const offEvents = bindMazeEvents()
    const offCommands = registerMazeCommands()
    const offAuto = bindAutoApply()
    return () => {
      offAuto()
      offEvents()
      offCommands()
    }
  }, [])

  return (
    <div className={s.maze} data-testid="maze-editor" data-ready={doc ? '1' : undefined}>
      <HeaderActions>
        <MazeActions />
      </HeaderActions>
      <StatusSlot>{doc && <Status />}</StatusSlot>
      <GeneratorDialog />
      {!doc ? (
        <EmptyState title="Loading maze…" />
      ) : (
        <div className={s.body}>
          {left && <Toolbar />}
          <div className={s.center}>
            <ToolOptions />
            {preview3d ? (
              <SplitPane direction="horizontal" fixed="second" defaultSize={360} min={240} max={640} storageKey="maze.preview3d" className={s.split}>
                <div className={s.stage}>
                  <MazeCanvas />
                  <LevelBar />
                </div>
                <Maze3DPreview />
              </SplitPane>
            ) : (
              <div className={s.stage}>
                <MazeCanvas />
                <LevelBar />
              </div>
            )}
          </div>
          {right && <InspectorPanel />}
        </div>
      )}
    </div>
  )
}
