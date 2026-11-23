import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, CircleAlert, Check, Minus, Plus, Trash2, TriangleAlert } from 'lucide-react'
import { Badge, Button, EmptyState, IconButton, NumberField, PropRow, Section, Select, Spinner, Switch, cx } from '../../ds'
import { tileAt, tileIndices } from './edit'
import { requestResize } from './gridActions'
import { canResize } from './resize'
import { groupIssues, issueKey } from './focus'
import { SURFACES, SurfaceSwatch } from './ToolOptions'
import { selectDoc, useMaze, type PaintSurface } from './store'
import type { IssueDto, MazeDoc, Side, TileDoc, VictimDoc } from './types'
import { SIDES } from './types'
import { RING_NAMES, ringsFromHex, victimLabel } from './victims'
import s from './InspectorPanel.module.css'

const SIDE_NAME: Record<Side, string> = { N: 'north', E: 'east', S: 'south', W: 'west' }

/** Jump to an issue: switch floor, select the tile, pan/zoom there and pulse it. */
export function focusIssueInEditor(i: IssueDto): void {
  const m = useMaze.getState()
  m.setLevel(i.level)
  m.select({ level: i.level, tiles: [{ col: i.col, row: i.row }], victim: null })
  m.pulseTile(i.level, i.col, i.row)
}

function IssueRow({ issue, active }: { issue: IssueDto; active: boolean }) {
  const err = issue.severity === 'error'
  return (
    <li>
      <button
        type="button"
        className={cx(s.issue, active && s.issueOn)}
        data-severity={issue.severity}
        data-testid="issue-row"
        title={issue.code}
        onClick={() => focusIssueInEditor(issue)}
      >
        <span className={cx(s.sevIcon, err && s.err)} aria-label={err ? 'Error' : 'Warning'}>
          {err ? <CircleAlert size={14} /> : <TriangleAlert size={14} />}
        </span>
        <span className={s.msg}>{issue.message}</span>
        <span className={cx(s.where, 'tnum')}>
          F{issue.level} {issue.col},{issue.row}
          {issue.side ? ` ${issue.side}` : ''}
        </span>
      </button>
    </li>
  )
}

export function ValidationPanel() {
  const issues = useMaze((m) => m.issues)
  const validating = useMaze((m) => m.validating)
  const pulse = useMaze((m) => m.pulse)
  const g = groupIssues(issues)
  const act = (i: IssueDto) => !!pulse && pulse.level === i.level && pulse.col === i.col && pulse.row === i.row
  return (
    <Section
      title="Validation"
      actions={
        <span className={s.counts} data-testid="issue-counts">
          {validating && <Spinner />}
          <Badge variant={g.errors.length ? 'danger' : 'outline'}>{g.errors.length} errors</Badge>
          <Badge variant="outline">{g.warnings.length} warnings</Badge>
        </span>
      }
    >
      {issues.length === 0 ? (
        <p className={s.ok}>
          <Check size={14} /> {validating ? 'Checking…' : 'No rule violations.'}
        </p>
      ) : (
        <div className={s.issues} data-testid="issue-list">
          {g.errors.length > 0 && (
            <ul className={s.list} aria-label="Errors">
              {g.errors.map((i) => (
                <IssueRow key={issueKey(i)} issue={i} active={act(i)} />
              ))}
            </ul>
          )}
          {g.warnings.length > 0 && (
            <ul className={s.list} aria-label="Warnings">
              {g.warnings.map((i) => (
                <IssueRow key={issueKey(i)} issue={i} active={act(i)} />
              ))}
            </ul>
          )}
        </div>
      )}
    </Section>
  )
}

function VictimProps({ v }: { v: VictimDoc }) {
  const dispatch = useMaze((m) => m.dispatch)
  const subtypes = v.category === 'smiley' ? ['happy', 'sad', 'neutral'] : ['harmed', 'stable', 'unharmed', 'fake_decoy']
  const upd = (patch: Partial<Omit<VictimDoc, 'id'>>) => dispatch({ type: 'updateVictim', id: v.id, patch })
  return (
    <Section
      title={victimLabel(v)}
      actions={<Button size="sm" variant="danger" icon={<Trash2 />} onClick={() => dispatch({ type: 'removeVictim', id: v.id })} data-testid="victim-delete">Delete</Button>}
    >
      <PropRow label="Location">
        <span className={cx(s.mono, 'tnum')}>
          F{v.level} {v.col},{v.row} {SIDE_NAME[v.side]} wall
        </span>
      </PropRow>
      <PropRow label="Subtype">
        <Select size="sm" aria-label="Victim subtype" value={v.subtype} options={subtypes.map((x) => ({ value: x, label: x }))} onChange={(x) => upd({ subtype: x })} />
      </PropRow>
      <PropRow label="Along wall">
        <NumberField size="sm" aria-label="Position along the wall" value={v.wall_pos.x} min={0} max={1} step={0.05} onChange={(x) => upd({ wall_pos: { ...v.wall_pos, x } })} />
      </PropRow>
      <PropRow label="Rotation">
        <NumberField size="sm" aria-label="Rotation" value={v.rotation_deg} min={-180} max={180} step={1} unit="deg" onChange={(x) => upd({ rotation_deg: x })} />
      </PropRow>
      <PropRow label="Diameter">
        <NumberField size="sm" aria-label="Diameter" value={v.diameter_mm} min={20} max={100} step={1} unit="mm" onChange={(x) => upd({ diameter_mm: x })} />
      </PropRow>
      {v.category === 'cognitive' && v.rings.length > 0 && (
        <PropRow label="Rings">
          <span className={s.mono}>{ringsFromHex(v.rings).map((r) => RING_NAMES[r]).join(' · ')}</span>
        </PropRow>
      )}
    </Section>
  )
}

function TileProps({ doc, level, cells }: { doc: MazeDoc; level: number; cells: { col: number; row: number }[] }) {
  const dispatch = useMaze((m) => m.dispatch)
  const tiles = cells.map((c) => tileAt(doc, level, c.col, c.row)).filter((t): t is TileDoc => !!t)
  const one = tiles.length === 1 ? tiles[0] : null
  const same = <T,>(f: (t: TileDoc) => T): T | null => (tiles.length && tiles.every((t) => f(t) === f(tiles[0])) ? f(tiles[0]) : null)
  const surface = same((t) => t.surface)
  const hazard = same((t) => t.hazard_zone)
  const debris = same((t) => t.debris)
  const paint = (surf: PaintSurface) => {
    useMaze.getState().setSurface(surf)
    dispatch({ type: 'paint', level, cells, surface: surf })
  }
  const rampTile = cells.length === 1 ? tileIndices(doc, level, cells[0].col, cells[0].row).map((i) => doc.tiles[i]).find((t) => t.surface === 'ramp' && t.ramp) : undefined
  return (
    <>
    {rampTile && <RampProps doc={doc} level={level} ramp={rampTile} />}
    <Section title={one ? `Tile ${one.col},${one.row}` : `${cells.length} tiles`} actions={<span className={s.faintMono}>Floor {level}</span>}>
      <PropRow label="Surface">
        <div className={s.swatches} role="group" aria-label="Tile surface">
          {SURFACES.map((x) => (
            <SurfaceSwatch compact key={x.value} value={x.value} active={surface === x.value} onClick={() => paint(x.value)} />
          ))}
        </div>
      </PropRow>
      <PropRow label="Hazard zone">
        <Switch aria-label="Hazard zone" checked={!!hazard} onChange={(value) => dispatch({ type: 'setTileFlag', level, cells, flag: 'hazard_zone', value })} />
      </PropRow>
      <PropRow label="Debris">
        <Switch aria-label="Debris" checked={!!debris} onChange={(value) => dispatch({ type: 'setTileFlag', level, cells, flag: 'debris', value })} />
      </PropRow>
      {one && (
        <>
          <PropRow label="Walls">
            <div className={s.walls}>
              {SIDES.map((sd) => (
                <label key={sd} className={s.wallBox}>
                  <input
                    type="checkbox"
                    checked={one.walls[sd]}
                    aria-label={`Wall ${SIDE_NAME[sd]}`}
                    onChange={() => dispatch({ type: 'toggleWall', level, col: one.col, row: one.row, side: sd })}
                  />
                  {sd}
                </label>
              ))}
            </div>
          </PropRow>
          <PropRow label="Speed bump">
            <Select
              size="sm"
              aria-label="Speed bump"
              value={one.speed_bump?.orientation ?? 'none'}
              options={[{ value: 'none', label: 'None' }, { value: 'E-W', label: 'East-west' }, { value: 'N-S', label: 'North-south' }]}
              onChange={(x) => dispatch({ type: 'setBump', level, cells, bump: x === 'none' ? null : { height_mm: one.speed_bump?.height_mm ?? 15, orientation: x as 'E-W' | 'N-S' } })}
            />
          </PropRow>
          <PropRow label="Obstacles">
            <span className={s.mono}>{one.obstacles.length ? `${one.obstacles.length} placed` : 'none'}</span>
            {one.obstacles.length > 0 && (
              <Button size="sm" variant="ghost" onClick={() => dispatch({ type: 'removeObstacle', level, col: one.col, row: one.row, index: one.obstacles.length - 1 })}>
                Remove last
              </Button>
            )}
          </PropRow>
        </>
      )}
      <div className={s.actions}>
        <Button size="sm" onClick={() => dispatch({ type: 'clearTiles', level, cells })}>Reset tiles</Button>
        <Button size="sm" variant="danger" onClick={() => dispatch({ type: 'eraseTiles', level, cells })}>Erase</Button>
      </div>
    </Section>
    </>
  )
}

const EDGES: { side: Side; label: string }[] = [
  { side: 'N', label: 'Top' },
  { side: 'S', label: 'Bottom' },
  { side: 'W', label: 'Left' },
  { side: 'E', label: 'Right' },
]

/** Add or remove a row/column at any edge. Removing content asks first (see requestResize). */
function GridResize({ doc }: { doc: MazeDoc }) {
  return (
    <Section title="Grid size" actions={<span className={s.faintMono}>{doc.cols} x {doc.rows}</span>}>
      {EDGES.map(({ side, label }) => (
        <PropRow key={side} label={label}>
          <span className={s.stepper}>
            <IconButton size="sm" variant="default" label={`Remove ${label.toLowerCase()} ${side === 'N' || side === 'S' ? 'row' : 'column'}`} icon={<Minus />} disabled={!canResize(doc, side, -1)} onClick={() => requestResize(side, -1)} data-testid={`grid-remove-${side}`} />
            <IconButton size="sm" variant="default" label={`Add ${label.toLowerCase()} ${side === 'N' || side === 'S' ? 'row' : 'column'}`} icon={<Plus />} disabled={!canResize(doc, side, 1)} onClick={() => requestResize(side, 1)} data-testid={`grid-add-${side}`} />
          </span>
        </PropRow>
      ))}
    </Section>
  )
}

const MAX_RAMP_DEG = 25

/** Properties of the ramp on a tile. Stairs are not modelled by the 3D builder: they load as ramps, so this is the stairs editor too. */
function RampProps({ doc, level, ramp }: { doc: MazeDoc; level: number; ramp: TileDoc }) {
  const dispatch = useMaze((m) => m.dispatch)
  const r = ramp.ramp!
  const start = ramp.elevation_mm ?? doc.levels.find((l) => l.level === level)?.elevation_mm ?? 0
  const deg = (Math.atan2(Math.abs(r.end_elevation_mm - start), doc.settings.tile_size_mm) * 180) / Math.PI
  const at = { level, col: ramp.col, row: ramp.row }
  const move = (dc: number, dr: number) => {
    dispatch({ type: 'moveRamp', ...at, toCol: ramp.col + dc, toRow: ramp.row + dr })
    useMaze.getState().select({ level, tiles: [{ col: ramp.col + dc, row: ramp.row + dr }], victim: null })
  }
  const inB = (dc: number, dr: number) => ramp.col + dc >= 0 && ramp.row + dr >= 0 && ramp.col + dc < doc.cols && ramp.row + dr < doc.rows
  return (
    <Section title="Ramp / stairs" actions={<Button size="sm" variant="danger" icon={<Trash2 />} onClick={() => dispatch({ type: 'removeRamp', ...at })} data-testid="ramp-remove">Remove</Button>}>
      <PropRow label="Rises to">
        <Select size="sm" aria-label="Ramp direction" value={r.direction} options={SIDES.map((x) => ({ value: x, label: SIDE_NAME[x] }))} onChange={(x) => dispatch({ type: 'updateRamp', ...at, direction: x as Side })} />
      </PropRow>
      <PropRow label="End height">
        <NumberField size="sm" aria-label="Ramp end height" value={r.end_elevation_mm} min={0} max={2000} step={5} unit="mm" onChange={(x) => dispatch({ type: 'updateRamp', ...at, end_elevation_mm: x })} />
      </PropRow>
      <PropRow label="Incline">
        <span className={cx(s.mono, 'tnum', deg > MAX_RAMP_DEG && s.bad)} data-testid="ramp-incline">{deg.toFixed(1)} deg{deg > MAX_RAMP_DEG ? ` (max ${MAX_RAMP_DEG})` : ''}</span>
      </PropRow>
      <PropRow label="Move">
        <span className={s.stepper}>
          {([['N', 0, -1], ['W', -1, 0], ['S', 0, 1], ['E', 1, 0]] as const).map(([sd, dc, dr]) => (
            <IconButton key={sd} size="sm" variant="default" label={`Move ramp ${SIDE_NAME[sd]}`} icon={sd === 'N' ? <ArrowUp /> : sd === 'S' ? <ArrowDown /> : sd === 'W' ? <ArrowLeft /> : <ArrowRight />} disabled={!inB(dc, dr)} onClick={() => move(dc, dr)} data-testid={`ramp-move-${sd}`} />
          ))}
        </span>
      </PropRow>
      <p className={s.faint}>The 3D builder has no separate stairs model: stairs load as ramps.</p>
    </Section>
  )
}

function MazeProps({ doc }: { doc: MazeDoc }) {
  const dispatch = useMaze((m) => m.dispatch)
  const surfaces = new Map<string, number>()
  for (const t of doc.tiles) surfaces.set(t.surface, (surfaces.get(t.surface) ?? 0) + 1)
  return (
    <Section title="Maze">
      <PropRow label="Name">
        <input className={s.name} aria-label="Maze name" value={doc.name} onChange={(e) => dispatch({ type: 'rename', name: e.target.value })} />
      </PropRow>
      <PropRow label="Grid">
        <span className={cx(s.mono, 'tnum')}>{doc.cols} x {doc.rows} tiles, {doc.levels.length || 1} floor{doc.levels.length > 1 ? 's' : ''}</span>
      </PropRow>
      <PropRow label="Tile">
        <span className={cx(s.mono, 'tnum')}>{doc.settings.tile_size_mm} mm, walls {doc.settings.wall_height_mm} mm</span>
      </PropRow>
      <PropRow label="Start">
        <span className={cx(s.mono, 'tnum')}>{doc.start.col},{doc.start.row}, {Math.round(doc.start.heading_deg)} deg</span>
      </PropRow>
      <PropRow label="Victims">
        <span className={cx(s.mono, 'tnum')}>{doc.victims.length}</span>
      </PropRow>
      <p className={s.faint}>Select tiles or victims on the canvas to edit their properties.</p>
    </Section>
  )
}

function MazeInspector({ doc }: { doc: MazeDoc }) {
  return (
    <>
      <MazeProps doc={doc} />
      <GridResize doc={doc} />
    </>
  )
}

/** Right-hand inspector: selection properties and the validation list. */
export function InspectorPanel() {
  const doc = useMaze(selectDoc)
  const sel = useMaze((m) => m.selection)
  if (!doc) return null
  const victim = sel.victim ? doc.victims.find((v) => v.id === sel.victim) : null
  return (
    <aside className={s.panel} aria-label="Inspector" data-testid="maze-inspector">
      <div className={s.scroll}>
        {victim ? <VictimProps v={victim} /> : sel.tiles.length ? <TileProps doc={doc} level={sel.level} cells={sel.tiles} /> : <MazeInspector doc={doc} />}
        <ValidationPanel />
      </div>
    </aside>
  )
}

export function NoMaze() {
  return <EmptyState title="Loading maze…" />
}
