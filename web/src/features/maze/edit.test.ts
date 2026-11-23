import { describe, expect, it } from 'vitest'
import { applyAction, blankDoc, defaultBump, defaultObstacle, hasWall, levelList, nextVictimId, sideEdge, tileAt, wallFraction, type Action } from './edit'
import { HISTORY_CAP, canRedo, canUndo, initHistory, pushHistory, redoHistory, undoHistory } from './history'
import type { MazeDoc } from './types'
import { makeVictim, ringState, ringSum } from './victims'

const base = (): MazeDoc => blankDoc(4, 3, 'T')
const run = (d: MazeDoc, ...a: Action[]) => a.reduce(applyAction, d)

describe('walls', () => {
  it('setEdge writes both neighbours and removes orphaned victims', () => {
    let d = base()
    d = run(d, { type: 'setEdge', level: 0, edge: { o: 'v', col: 2, row: 1 }, value: true })
    expect(tileAt(d, 0, 2, 1)!.walls.W).toBe(true)
    expect(tileAt(d, 0, 1, 1)!.walls.E).toBe(true)
    d = run(d, { type: 'addVictim', victim: makeVictim('a', { level: 0, col: 2, row: 1, side: 'W', x: 0.5 }, { kind: 'happy', rings: [] }) })
    expect(d.victims).toHaveLength(1)
    d = run(d, { type: 'setEdge', level: 0, edge: { o: 'v', col: 2, row: 1 }, value: false })
    expect(tileAt(d, 0, 2, 1)!.walls.W).toBe(false)
    expect(tileAt(d, 0, 1, 1)!.walls.E).toBe(false)
    expect(d.victims).toHaveLength(0)
  })

  it('toggleWall flips a shared edge and is a no-op reference when nothing changes', () => {
    const d = base()
    const on = run(d, { type: 'toggleWall', level: 0, col: 1, row: 1, side: 'N' })
    expect(hasWall(on, 0, { o: 'h', col: 1, row: 1 })).toBe(true)
    expect(tileAt(on, 0, 1, 0)!.walls.S).toBe(true)
    expect(run(on, { type: 'toggleWall', level: 0, col: 1, row: 0, side: 'S' })).not.toBe(on)
    expect(applyAction(d, { type: 'setEdge', level: 0, edge: { o: 'h', col: 1, row: 1 }, value: false })).toBe(d)
  })

  it('sideEdge maps all four sides to canonical edges', () => {
    expect(sideEdge(2, 1, 'N')).toEqual({ o: 'h', col: 2, row: 1 })
    expect(sideEdge(2, 1, 'S')).toEqual({ o: 'h', col: 2, row: 2 })
    expect(sideEdge(2, 1, 'W')).toEqual({ o: 'v', col: 2, row: 1 })
    expect(sideEdge(2, 1, 'E')).toEqual({ o: 'v', col: 3, row: 1 })
  })
})

describe('tiles', () => {
  it('paint changes the surface of several cells and returns the same doc when already painted', () => {
    const d = base()
    const p = run(d, { type: 'paint', level: 0, cells: [{ col: 0, row: 0 }, { col: 1, row: 0 }, { col: 1, row: 0 }], surface: 'blue' })
    expect(tileAt(p, 0, 0, 0)!.surface).toBe('blue')
    expect(tileAt(p, 0, 1, 0)!.surface).toBe('blue')
    expect(tileAt(p, 0, 2, 0)!.surface).toBe('standard')
    expect(applyAction(p, { type: 'paint', level: 0, cells: [{ col: 0, row: 0 }], surface: 'blue' })).toBe(p)
    expect(d.tiles).not.toBe(p.tiles) // immutable
    expect(tileAt(d, 0, 0, 0)!.surface).toBe('standard')
  })

  it('paint creates missing tiles on an upper floor but ignores out-of-bounds cells', () => {
    let d = run(base(), { type: 'addLevel' })
    expect(levelList(d)).toEqual([0, 1])
    d = run(d, { type: 'paint', level: 1, cells: [{ col: 1, row: 1 }, { col: 9, row: 9 }], surface: 'silver' })
    expect(tileAt(d, 1, 1, 1)!.surface).toBe('silver')
    expect(d.tiles.filter((t) => t.level === 1)).toHaveLength(1)
  })

  it('setCheckpoint toggles silver', () => {
    const d = run(base(), { type: 'setCheckpoint', level: 0, cells: [{ col: 2, row: 2 }], on: true })
    expect(tileAt(d, 0, 2, 2)!.surface).toBe('silver')
    const off = run(d, { type: 'setCheckpoint', level: 0, cells: [{ col: 2, row: 2 }], on: false })
    expect(tileAt(off, 0, 2, 2)!.surface).toBe('standard')
    const blue = run(base(), { type: 'paint', level: 0, cells: [{ col: 0, row: 0 }], surface: 'blue' })
    expect(run(blue, { type: 'setCheckpoint', level: 0, cells: [{ col: 0, row: 0 }], on: false })).toBe(blue)
  })

  it('ramp sets direction + end elevation and painting over it restores a floor tile', () => {
    let d = run(base(), { type: 'addLevel' })
    d = run(d, { type: 'ramp', level: 0, col: 1, row: 1, direction: 'E' })
    const r = tileAt(d, 0, 1, 1)!
    expect(r.surface).toBe('ramp')
    expect(r.ramp).toEqual({ direction: 'E', end_elevation_mm: 80 })
    expect(r.elevation_mm).toBe(0)
    d = run(d, { type: 'ramp', level: 0, col: 1, row: 1, direction: 'S' })
    expect(tileAt(d, 0, 1, 1)!.ramp!.direction).toBe('S')
    d = run(d, { type: 'paint', level: 0, cells: [{ col: 1, row: 1 }], surface: 'standard' })
    expect(tileAt(d, 0, 1, 1)).toMatchObject({ surface: 'standard', ramp: null })
  })

  it('clearTiles resets features, eraseTiles removes tiles and their victims', () => {
    let d = run(base(), { type: 'paint', level: 0, cells: [{ col: 0, row: 0 }], surface: 'red' }, { type: 'setTileFlag', level: 0, cells: [{ col: 0, row: 0 }], flag: 'debris', value: true })
    d = run(d, { type: 'clearTiles', level: 0, cells: [{ col: 0, row: 0 }] })
    expect(tileAt(d, 0, 0, 0)).toMatchObject({ surface: 'standard', debris: false })
    d = run(d, { type: 'addVictim', victim: makeVictim('v', { level: 0, col: 0, row: 0, side: 'N', x: 0.5 }, { kind: 'sad', rings: [] }) })
    d = run(d, { type: 'eraseTiles', level: 0, cells: [{ col: 0, row: 0 }] })
    expect(tileAt(d, 0, 0, 0)).toBeUndefined()
    expect(d.victims).toHaveLength(0)
  })

  it('flags, bumps and obstacles', () => {
    const c = [{ col: 1, row: 1 }]
    let d = run(base(), { type: 'setTileFlag', level: 0, cells: c, flag: 'hazard_zone', value: true }, { type: 'setBump', level: 0, cells: c, bump: defaultBump('N-S') })
    expect(tileAt(d, 0, 1, 1)).toMatchObject({ hazard_zone: true, speed_bump: { orientation: 'N-S' } })
    d = run(d, { type: 'addObstacle', level: 0, col: 1, row: 1, obstacle: defaultObstacle(0.3, 0.4, 'box') })
    expect(tileAt(d, 0, 1, 1)!.obstacles).toEqual([expect.objectContaining({ shape: 'box', x: 0.3, y: 0.4 })])
    d = run(d, { type: 'removeObstacle', level: 0, col: 1, row: 1, index: 0 }, { type: 'setBump', level: 0, cells: c, bump: null })
    expect(tileAt(d, 0, 1, 1)).toMatchObject({ obstacles: [], speed_bump: null })
    expect(applyAction(d, { type: 'removeObstacle', level: 0, col: 1, row: 1, index: 3 })).toBe(d)
  })
})

describe('start, victims, levels', () => {
  it('setStart moves the start and keeps or sets the heading', () => {
    const d = base()
    const s = run(d, { type: 'setStart', col: 2, row: 1 })
    expect(s.start).toEqual({ col: 2, row: 1, heading_deg: 0 })
    expect(run(s, { type: 'setStart', col: 2, row: 1, heading_deg: 90 }).start.heading_deg).toBe(90)
    expect(applyAction(s, { type: 'setStart', col: 2, row: 1 })).toBe(s)
    expect(applyAction(s, { type: 'setStart', col: 40, row: 1 })).toBe(s)
  })

  it('victims only live on existing walls; add, move, update and remove', () => {
    const d = base()
    const v = makeVictim('v1', { level: 0, col: 1, row: 1, side: 'N', x: 0.4 }, { kind: 'happy', rings: [] })
    expect(applyAction(d, { type: 'addVictim', victim: v })).toBe(d) // no wall there
    let w = run(d, { type: 'toggleWall', level: 0, col: 1, row: 1, side: 'N' }, { type: 'addVictim', victim: v })
    expect(w.victims.map((x) => x.id)).toEqual(['v1'])
    expect(applyAction(w, { type: 'addVictim', victim: v })).toBe(w) // duplicate id
    expect(nextVictimId(w)).toBe('v-edit-2')
    w = run(w, { type: 'moveVictim', id: 'v1', level: 0, col: 1, row: 0, side: 'S', x: 0.8 })
    expect(w.victims[0]).toMatchObject({ col: 1, row: 0, side: 'S', wall_pos: { x: 0.8 } })
    expect(applyAction(w, { type: 'moveVictim', id: 'v1', level: 0, col: 3, row: 2, side: 'N', x: 0.5 })).toBe(w) // target has no wall
    w = run(w, { type: 'updateVictim', id: 'v1', patch: { subtype: 'sad', rotation_deg: 10 } })
    expect(w.victims[0]).toMatchObject({ subtype: 'sad', rotation_deg: 10 })
    w = run(w, { type: 'removeVictim', id: 'v1' })
    expect(w.victims).toEqual([])
    expect(applyAction(w, { type: 'removeVictim', id: 'v1' })).toBe(w)
  })

  it('cognitive victims derive the subtype from the ring sum', () => {
    expect(ringState(ringSum([2, 1, 0, -1, 0]))).toBe('harmed')
    expect(ringState(1)).toBe('stable')
    expect(ringState(0)).toBe('unharmed')
    expect(ringState(-3)).toBe('fake')
    const v = makeVictim('c', { level: 0, col: 0, row: 0, side: 'N', x: 0.5 }, { kind: 'cognitive', rings: [2, -2, 0, 1, -1] })
    expect(v).toMatchObject({ category: 'cognitive', subtype: 'unharmed' })
    expect(v.rings).toHaveLength(5)
    expect(makeVictim('f', { level: 0, col: 0, row: 0, side: 'N', x: 0.5 }, { kind: 'fake', rings: [] }).subtype).toBe('fake_decoy')
  })

  it('levels: add and remove the top floor; the ground floor stays', () => {
    let d = run(base(), { type: 'addLevel' }, { type: 'addLevel' })
    expect(d.levels.map((l) => l.elevation_mm)).toEqual([0, 80, 160])
    expect(applyAction(d, { type: 'removeLevel', level: 1 })).toBe(d)
    d = run(d, { type: 'paint', level: 2, cells: [{ col: 0, row: 0 }], surface: 'blue' }, { type: 'removeLevel', level: 2 })
    expect(levelList(d)).toEqual([0, 1])
    expect(d.tiles.every((t) => t.level < 2)).toBe(true)
    expect(applyAction(d, { type: 'removeLevel', level: 0 })).toBe(d)
  })

  it('rename', () => {
    const d = base()
    expect(run(d, { type: 'rename', name: 'X' }).name).toBe('X')
    expect(applyAction(d, { type: 'rename', name: 'T' })).toBe(d)
  })

  it('wallFraction runs left to right as seen from inside', () => {
    expect(wallFraction('N', 0.2, 0.05)).toBeCloseTo(0.2)
    expect(wallFraction('S', 0.2, 0.95)).toBeCloseTo(0.8)
    expect(wallFraction('E', 0.95, 0.3)).toBeCloseTo(0.3)
    expect(wallFraction('W', 0.05, 0.3)).toBeCloseTo(0.7)
  })
})

describe('undo / redo history', () => {
  it('walks through every action and back', () => {
    const actions: Action[] = [
      { type: 'toggleWall', level: 0, col: 1, row: 1, side: 'N' },
      { type: 'paint', level: 0, cells: [{ col: 0, row: 0 }], surface: 'black' },
      { type: 'setStart', col: 3, row: 2 },
      { type: 'addLevel' },
      { type: 'rename', name: 'Z' },
    ]
    let h = initHistory(base())
    const snaps = [h.present]
    for (const a of actions) {
      h = pushHistory(h, applyAction(h.present, a))
      snaps.push(h.present)
    }
    expect(h.past).toHaveLength(actions.length)
    for (let i = actions.length - 1; i >= 0; i--) {
      h = undoHistory(h)
      expect(h.present).toBe(snaps[i])
    }
    expect(canUndo(h)).toBe(false)
    expect(undoHistory(h)).toBe(h)
    for (let i = 1; i <= actions.length; i++) {
      h = redoHistory(h)
      expect(h.present).toBe(snaps[i])
    }
    expect(canRedo(h)).toBe(false)
  })

  it('a new edit after undo clears redo; no-op pushes are ignored; the cap is 200', () => {
    let h = initHistory(base())
    h = pushHistory(h, run(h.present, { type: 'rename', name: 'A' }))
    h = undoHistory(h)
    expect(canRedo(h)).toBe(true)
    expect(pushHistory(h, h.present)).toBe(h)
    h = pushHistory(h, run(h.present, { type: 'rename', name: 'B' }))
    expect(canRedo(h)).toBe(false)
    for (let i = 0; i < HISTORY_CAP + 30; i++) h = pushHistory(h, run(h.present, { type: 'rename', name: `n${i}` }))
    expect(h.past).toHaveLength(HISTORY_CAP)
  })
})
