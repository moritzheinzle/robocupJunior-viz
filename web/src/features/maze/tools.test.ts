import { beforeEach, describe, expect, it } from 'vitest'
import type { View } from '../arena/map/draw'
import { blankDoc, hasWall, tileAt } from './edit'
import { docToMapModel } from './mapModel'
import { selectCanUndo, selectDirty, useMaze } from './store'
import { startSession } from './tools'

const S = 64
const view: View = { scale: S, ox: 10, oy: 10 }
const at = (gx: number, gy: number): [number, number] => [view.ox + gx * S, view.oy + gy * S]
const none = { shift: false, alt: false }
const doc = () => useMaze.getState().hist!.present

beforeEach(() => {
  useMaze.getState().load(blankDoc(5, 4, 'T'))
  useMaze.setState({ tool: 'select', level: 0 })
})

describe('canvas gestures', () => {
  it('wall tool: one drag along edges draws a run and is one undo step', () => {
    useMaze.getState().setTool('wall')
    const s = startSession('wall', false, () => view, at(1.5, 1.06), none) // top edge of (1,1)
    s.move(at(2.5, 1.06), none)
    s.move(at(3.5, 1.06), none)
    s.up()
    for (const c of [1, 2, 3]) expect(hasWall(doc(), 0, { o: 'h', col: c, row: 1 })).toBe(true)
    expect(useMaze.getState().hist!.past).toHaveLength(1)
    useMaze.getState().undo()
    expect(hasWall(doc(), 0, { o: 'h', col: 2, row: 1 })).toBe(false)
    useMaze.getState().redo()
    expect(hasWall(doc(), 0, { o: 'h', col: 3, row: 1 })).toBe(true)
  })

  it('wall tool: dragging from an existing wall erases the run', () => {
    useMaze.getState().dispatch({ type: 'setEdge', level: 0, edge: { o: 'h', col: 1, row: 1 }, value: true })
    useMaze.getState().dispatch({ type: 'setEdge', level: 0, edge: { o: 'h', col: 2, row: 1 }, value: true })
    const s = startSession('wall', false, () => view, at(1.5, 1.06), none)
    s.move(at(2.5, 1.06), none)
    s.up()
    expect(hasWall(doc(), 0, { o: 'h', col: 1, row: 1 })).toBe(false)
    expect(hasWall(doc(), 0, { o: 'h', col: 2, row: 1 })).toBe(false)
  })

  it('paint tool: a fast drag leaves no gaps; right button paints white; alt picks', () => {
    useMaze.setState({ tool: 'paint', surface: 'blue' })
    const s = startSession('paint', false, () => view, at(0.5, 0.5), none)
    s.move(at(3.5, 0.5), none) // one big jump
    s.up()
    for (const c of [0, 1, 2, 3]) expect(tileAt(doc(), 0, c, 0)!.surface).toBe('blue')
    const r = startSession('paint', true, () => view, at(1.5, 0.5), none)
    r.up()
    expect(tileAt(doc(), 0, 1, 0)!.surface).toBe('standard')
    startSession('paint', false, () => view, at(2.5, 0.5), { shift: false, alt: true }).up()
    expect(useMaze.getState().surface).toBe('blue')
  })

  it('paint tool with shift fills a rectangle on release', () => {
    useMaze.setState({ tool: 'paint', surface: 'red' })
    const s = startSession('paint', false, () => view, at(0.5, 0.5), { shift: true, alt: false })
    s.move(at(2.5, 1.5), { shift: true, alt: false })
    expect(tileAt(doc(), 0, 1, 1)!.surface).toBe('standard')
    s.up()
    expect(doc().tiles.filter((t) => t.surface === 'red')).toHaveLength(6)
  })

  it('victim tool: places on an existing wall at the clicked position, drag slides it, right-click removes', () => {
    useMaze.setState({ tool: 'victim', victimKind: 'sad' })
    // the outer wall N of (1,0): click near the top edge, left third
    const s = startSession('victim', false, () => view, at(1.3, 0.1), none)
    expect(doc().victims).toHaveLength(1)
    expect(doc().victims[0]).toMatchObject({ col: 1, row: 0, side: 'N', subtype: 'sad' })
    expect(doc().victims[0].wall_pos.x).toBeCloseTo(0.3, 1)
    s.move(at(1.8, 0.1), none)
    s.up()
    expect(doc().victims[0].wall_pos.x).toBeCloseTo(0.8, 1)
    expect(useMaze.getState().hist!.past).toHaveLength(1)
    startSession('victim', true, () => view, at(1.8, 0.1), none).up()
    expect(doc().victims).toHaveLength(0)
    // no wall inside the maze: nothing is placed
    startSession('victim', false, () => view, at(2.5, 1.9), none).up()
    expect(doc().victims).toHaveLength(0)
  })

  it('victim tool places cognitive victims with the ring editor values', () => {
    useMaze.setState({ tool: 'victim', victimKind: 'cognitive', rings: [2, 1, -1, -1, 0], ringCount: 5 })
    startSession('victim', false, () => view, at(0.5, 0.1), none).up()
    expect(doc().victims[0]).toMatchObject({ category: 'cognitive', subtype: 'stable' })
  })

  it('select tool: click selects a tile, shift adds and toggles, marquee selects a block', () => {
    startSession('select', false, () => view, at(1.5, 1.5), none).up()
    expect(useMaze.getState().selection.tiles).toEqual([{ col: 1, row: 1 }])
    startSession('select', false, () => view, at(2.5, 1.5), { shift: true, alt: false }).up()
    expect(useMaze.getState().selection.tiles).toHaveLength(2)
    startSession('select', false, () => view, at(2.5, 1.5), { shift: true, alt: false }).up()
    expect(useMaze.getState().selection.tiles).toEqual([{ col: 1, row: 1 }])
    const m = startSession('select', false, () => view, at(0.5, 0.5), none)
    m.move(at(2.5, 1.5), none)
    expect(m.marquee).toEqual({ a: { col: 0, row: 0 }, b: { col: 2, row: 1 } })
    m.up()
    expect(useMaze.getState().selection.tiles).toHaveLength(6)
    expect(selectCanUndo(useMaze.getState())).toBe(false) // selecting is not an edit
  })

  it('start, checkpoint, ramp and feature tools', () => {
    startSession('start', false, () => view, at(3.5, 2.5), none).up()
    expect(doc().start).toMatchObject({ col: 3, row: 2, heading_deg: 0 })
    startSession('start', false, () => view, at(3.5, 2.5), none).up()
    expect(doc().start.heading_deg).toBe(90)
    startSession('checkpoint', false, () => view, at(0.5, 3.5), none).up()
    expect(tileAt(doc(), 0, 0, 3)!.surface).toBe('silver')
    startSession('checkpoint', false, () => view, at(0.5, 3.5), none).up()
    expect(tileAt(doc(), 0, 0, 3)!.surface).toBe('standard')
    startSession('ramp', false, () => view, at(1.9, 1.5), none).up() // right side: rises east
    expect(tileAt(doc(), 0, 1, 1)).toMatchObject({ surface: 'ramp', ramp: { direction: 'E' } })
    useMaze.setState({ feature: 'bump' })
    startSession('feature', false, () => view, at(2.5, 2.5), none).up()
    expect(tileAt(doc(), 0, 2, 2)!.speed_bump?.orientation).toBe('E-W')
    startSession('feature', false, () => view, at(2.5, 2.5), none).up()
    expect(tileAt(doc(), 0, 2, 2)!.speed_bump?.orientation).toBe('N-S')
    startSession('feature', false, () => view, at(2.5, 2.5), none).up()
    expect(tileAt(doc(), 0, 2, 2)!.speed_bump).toBeNull()
    useMaze.setState({ feature: 'cylinder' })
    startSession('feature', false, () => view, at(0.25, 2.25), none).up()
    expect(tileAt(doc(), 0, 0, 2)!.obstacles).toHaveLength(1)
    startSession('feature', false, () => view, at(0.25, 2.25), none).up()
    expect(tileAt(doc(), 0, 0, 2)!.obstacles).toHaveLength(0)
  })

  it('dirty follows the document reference: edit, undo back to the applied state', () => {
    expect(selectDirty(useMaze.getState())).toBe(false)
    useMaze.getState().dispatch({ type: 'rename', name: 'edited' })
    expect(selectDirty(useMaze.getState())).toBe(true)
    useMaze.getState().undo()
    expect(selectDirty(useMaze.getState())).toBe(false)
    useMaze.getState().dispatch({ type: 'rename', name: 'edited' })
    useMaze.getState().markApplied(doc())
    expect(selectDirty(useMaze.getState())).toBe(false)
  })
})

describe('map model adapter', () => {
  it('maps tiles, walls, obstacles and shows ramps on their own and the arrival floor', () => {
    let d = blankDoc(3, 3)
    const st = useMaze.getState()
    st.load(d)
    st.dispatch({ type: 'addLevel' })
    st.dispatch({ type: 'ramp', level: 0, col: 1, row: 1, direction: 'E' })
    st.dispatch({ type: 'addObstacle', level: 0, col: 0, row: 0, obstacle: { shape: 'cylinder', x: 0.5, y: 0.5, radius_mm: 30, width_mm: 60, depth_mm: 60, height_mm: 150 } })
    d = doc()
    const m0 = docToMapModel(d, 0)
    expect(m0.floors.map((f) => f.level)).toEqual([0, 1])
    expect(m0.floors[0].tiles).toHaveLength(9)
    expect(m0.floors[0].tiles[0].walls).toEqual({ N: true, E: false, S: false, W: true })
    expect(m0.floors[0].tiles[0].obstacles[0].r).toBeCloseTo(0.03)
    expect(m0.ramps).toEqual([{ col: 1, row: 1, dir: 'E', stairs: false, floors: [0] }])
    expect(docToMapModel(d, 1).ramps).toHaveLength(1)
    expect(docToMapModel(d, 2).ramps).toHaveLength(0)
  })
})
