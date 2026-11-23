import { ChevronDown, Download, Eye, FilePlus, FolderOpen, Save, ShieldCheck, Sparkles, Box } from 'lucide-react'
import { useState } from 'react'
import { Badge, Button, ConfirmDialog, Dialog, KeyHint, Menu, Popover, Select, Spinner, cx } from '../../ds'
import { formatBytes } from '../../lib/format'
import { formatCombo, useScope } from '../../lib/hotkeys'
import { applyToArena, defaultSavePath, guardDiscard, newBlankMaze, openMazeFile, saveMaze, validateNow } from './actions'
import { useMazeList } from './api'
import { selectDirty, selectDoc, selectUnsaved, useMaze } from './store'
import { useMazeUi } from './ui'
import s from './MazeActions.module.css'

/** Open a maze by file path (the ImGui "Custom Path" import). The server only reads inside its allowed roots. */
function OpenByPath({ onOpen }: { onOpen: (path: string) => void }) {
  const [path, setPath] = useState('')
  const go = () => path.trim() && onOpen(path.trim())
  return (
    <div className={s.byPath}>
      <input
        className={cx(s.input, s.pathInput)}
        aria-label="Maze file path"
        placeholder="Open a file by path…"
        value={path}
        spellCheck={false}
        onChange={(e) => setPath(e.target.value)}
        onKeyDown={(e) => e.key === 'Enter' && go()}
      />
      <Button size="sm" disabled={!path.trim()} onClick={go} data-testid="maze-open-path">
        Open
      </Button>
    </div>
  )
}

function OpenPopover() {
  const open = useMazeUi((u) => u.openMenu)
  const setOpen = useMazeUi((u) => u.setOpenMenu)
  const { data, isLoading, isError } = useMazeList(open)
  const curPath = useMaze((m) => m.path)
  return (
    <Popover
      open={open}
      onOpenChange={setOpen}
      width={400}
      padded={false}
      trigger={
        <Button size="sm" icon={<FolderOpen />} iconRight={<ChevronDown />} data-testid="maze-open">
          Open
        </Button>
      }
    >
      <div className={s.list} role="listbox" aria-label="Mazes" data-testid="maze-list">
        {isLoading && (
          <p className={s.empty}>
            <Spinner /> Loading…
          </p>
        )}
        {isError && <p className={s.empty}>Could not list mazes.</p>}
        {data?.mazes.map((m) => (
          <button
            key={m.path}
            type="button"
            role="option"
            aria-selected={m.path === curPath}
            disabled={!!m.error}
            className={cx(s.item, m.path === (curPath ?? data.current) && s.cur)}
            data-testid="maze-item"
            onClick={() => {
              setOpen(false)
              guardDiscard(`Opening ${m.name}`, () => void openMazeFile(m.path))
            }}
          >
            <span className={s.name}>{m.name}</span>
            <Badge variant="outline">{m.source}</Badge>
            <span className={cx(s.meta, 'tnum')}>
              {m.error ? 'unreadable' : `${m.cols}x${m.rows} · ${m.levels} floor${m.levels === 1 ? '' : 's'} · ${m.victims} victims`}
            </span>
            <span className={s.path}>
              {m.path} · {formatBytes(m.size_bytes)}
            </span>
          </button>
        ))}
      </div>
      <OpenByPath
        onOpen={(p) => {
          setOpen(false)
          guardDiscard(`Opening ${p}`, () => void openMazeFile(p))
        }}
      />
      <div className={s.foot}>
        <Button
          size="sm"
          variant="ghost"
          icon={<FilePlus />}
          onClick={() => {
            setOpen(false)
            newBlankMaze()
          }}
        >
          New blank maze
        </Button>
      </div>
    </Popover>
  )
}

function SaveAsDialog() {
  const open = useMazeUi((u) => u.saveAsOpen)
  const setOpen = useMazeUi((u) => u.setSaveAsOpen)
  useScope('dialog', open)
  const doc = useMaze(selectDoc)
  const [path, setPath] = useState('')
  const [format, setFormat] = useState<'2027' | 'v1'>('2027')
  const [busy, setBusy] = useState(false)
  const effective = path || (doc ? defaultSavePath(doc) : '')
  const submit = async () => {
    setBusy(true)
    const ok = await saveMaze(effective, format)
    setBusy(false)
    if (ok) setOpen(false)
  }
  return (
    <Dialog
      open={open}
      onOpenChange={setOpen}
      title="Save maze as"
      description="Relative paths are saved in the maze folder of the server state; absolute paths must be inside an allowed root."
      footer={
        <>
          <Button onClick={() => setOpen(false)}>Cancel</Button>
          <Button variant="primary" loading={busy} onClick={() => void submit()} data-testid="saveas-confirm">
            Save
          </Button>
        </>
      }
    >
      <div className={s.form}>
        <label className={s.field}>
          <span>File</span>
          <input className={s.input} aria-label="File path" value={effective} onChange={(e) => setPath(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && void submit()} />
        </label>
        <label className={s.field}>
          <span>Format</span>
          <Select
            size="sm"
            aria-label="Format"
            value={format}
            onChange={(v) => setFormat(v as '2027' | 'v1')}
            options={[
              { value: '2027', label: 'RCJMaze 2027.1 (.rcjmaze.json)' },
              { value: 'v1', label: 'Schema v1.0 (legacy)' },
            ]}
          />
        </label>
      </div>
    </Dialog>
  )
}

function ConfirmHost() {
  const c = useMazeUi((u) => u.confirm)
  const setConfirm = useMazeUi((u) => u.setConfirm)
  useScope('dialog', !!c)
  return (
    <ConfirmDialog
      open={!!c}
      onOpenChange={(o) => !o && setConfirm(null)}
      title={c?.title ?? ''}
      description={c?.description}
      confirmLabel={c?.confirmLabel ?? 'Continue'}
      destructive
      onConfirm={() => c?.run()}
    />
  )
}

/** Header actions: Open, Generate, Validate, Save, Apply to 3D (with dirty dot). */
export function MazeActions() {
  const dirty = useMaze(selectDirty)
  const unsaved = useMaze(selectUnsaved)
  const doc = useMaze(selectDoc)
  const validating = useMaze((m) => m.validating)
  const setGen = useMazeUi((u) => u.setGeneratorOpen)
  const setSaveAs = useMazeUi((u) => u.setSaveAsOpen)
  const preview3d = useMazeUi((u) => u.preview3d)
  const togglePreview3d = useMazeUi((u) => u.togglePreview3d)
  const has = !!doc
  return (
    <>
      <OpenPopover />
      <Button size="sm" icon={<Sparkles />} onClick={() => setGen(true)} data-testid="maze-generate">
        Generate…
        <KeyHint keys="G" />
      </Button>
      <div className={s.spacer} />
      <Button size="sm" icon={<ShieldCheck />} onClick={() => void validateNow()} loading={validating} disabled={!has} data-testid="maze-validate">
        Validate
      </Button>
      <Menu
        trigger={
          <Button size="sm" icon={<Save />} iconRight={<ChevronDown />} disabled={!has} data-testid="maze-save">
            {unsaved ? 'Save •' : 'Save'}
          </Button>
        }
        items={[
          { label: 'Save to maze folder', icon: <Save />, keys: formatCombo('Mod+S'), onSelect: () => doc && void saveMaze(defaultSavePath(doc)) },
          { label: 'Save as…', icon: <Download />, onSelect: () => setSaveAs(true) },
        ]}
        align="end"
      />
      <Button
        size="sm"
        icon={<Eye />}
        aria-pressed={preview3d}
        variant={preview3d ? 'primary' : 'default'}
        onClick={togglePreview3d}
        disabled={!has}
        data-testid="maze-preview-3d"
      >
        3D Preview
      </Button>
      <Button size="sm" variant="primary" icon={<Box />} onClick={() => void applyToArena()} disabled={!has} data-testid="maze-apply" data-dirty={dirty ? '1' : '0'}>
        Apply to 3D
        {dirty && <span className={s.dot} role="status" aria-label="Unapplied edits" data-testid="maze-dirty" />}
      </Button>
      <SaveAsDialog />
      <ConfirmHost />
    </>
  )
}
