import { describe, expect, it } from 'vitest'
import { mazeTiles } from '../../../ds/data-colors'
import { drawMap, fitView, screenToTile, tileToScreen, worldToScreen, zoomAt } from './draw'
import { buildMapModel, type MazeDoc } from './model'

const doc: MazeDoc = {
  metadata: { name: 't', tile_size_mm: 300 },
  environment: {
    start_tile: { floor: 0, x: 0, y: 0 },
    floors: [
      {
        level: 0,
        dimensions: { width: 3, height: 2 },
        cells: [
          { x: 0, y: 0, type: 'start', walls: { N: { type: 'solid' }, W: { type: 'solid' } } },
          { x: 1, y: 0, surface: 'silver', walls: { N: { type: 'solid', victims: [{ category: 'smiley' }] } } },
          { x: 2, y: 1, surface: 'black' },
        ],
      },
      { level: 1, elevation_mm: 250, grid_offset: { x: 4, y: 0 }, dimensions: { width: 2, height: 2 }, cells: [{ x: 0, y: 0 }] },
    ],
    connections: [{ type: 'ramp', from: { floor: 0, x: 2, y: 0, exit_dir: 'E' }, length_tiles: 1 }],
  },
}

/** Records every canvas call by name. */
function recorder() {
  const calls: { fn: string; args: unknown[] }[] = []
  const ctx = new Proxy(
    {},
    {
      get: (_t, name: string) => (...args: unknown[]) => void calls.push({ fn: name, args }),
      set: () => true,
    },
  ) as unknown as CanvasRenderingContext2D
  return { ctx, calls }
}

describe('map model', () => {
  it('puts floors on the world grid and derives ramp tiles', () => {
    const m = buildMapModel(doc)
    expect([m.cols, m.rows]).toEqual([6, 2])
    expect(m.floors[1].tiles[0]).toMatchObject({ col: 4, row: 0 })
    expect(m.ramps).toEqual([{ col: 3, row: 0, dir: 'E', stairs: false, floors: [0] }])
  })
})

describe('view transform', () => {
  it('fits and centres the maze', () => {
    const v = fitView({ cols: 4, rows: 2 }, 440, 240, 20)
    expect(v.scale).toBe(100)
    expect(tileToScreen(v, 0, 0)).toEqual([20, 20])
    expect(tileToScreen(v, 4, 2)).toEqual([420, 220])
  })

  it('round-trips screen and tile coordinates and zooms around the cursor', () => {
    const v = { scale: 50, ox: 10, oy: 30 }
    const [tx, ty] = screenToTile(v, 160, 130)
    expect(tileToScreen(v, tx, ty)).toEqual([160, 130])
    const z = zoomAt(v, 160, 130, 2)
    expect(z.scale).toBe(100)
    expect(screenToTile(z, 160, 130)).toEqual([tx, ty])
  })

  it('maps world metres to screen', () => {
    expect(worldToScreen({ scale: 100, ox: 0, oy: 0 }, 0.3, 0.15, 0.45)).toEqual([50, 150])
  })
})

describe('drawMap', () => {
  const model = buildMapModel(doc)
  const opt = { theme: 'light' as const, palette: { bg: 'bg', text: 'fg', muted: 'm', danger: 'd' }, floor: 0, showOverlay: true }
  const view = { scale: 60, ox: 0, oy: 0 }

  it('paints tiles with the rule colours and the robot triangle', () => {
    const { ctx, calls } = recorder()
    drawMap(ctx, model, view, { w: 400, h: 200 }, null, { x: 0.15, z: 0.15, yawDeg: 90, floor: 0 }, opt)
    expect(calls.filter((c) => c.fn === 'fillRect').length).toBeGreaterThanOrEqual(4)
    expect(calls.some((c) => c.fn === 'closePath')).toBe(true) // robot
    expect(calls.some((c) => c.fn === 'lineTo')).toBe(true) // walls
  })

  it('draws the SLAM overlay only when enabled', () => {
    const overlay = { visited: [[0, 0, 0]], walls: [[0, 0, 0, 3]], victims: [{ col: 1, row: 0, floor: 0, side: 'north', label: 'happy' }] }
    const on = recorder()
    drawMap(on.ctx, model, view, { w: 400, h: 200 }, overlay, null, opt)
    const off = recorder()
    drawMap(off.ctx, model, view, { w: 400, h: 200 }, overlay, null, { ...opt, showOverlay: false })
    expect(on.calls.length).toBeGreaterThan(off.calls.length)
  })

  it('uses the maze tile palette', () => {
    expect(mazeTiles.silver).toMatch(/^#/)
  })
})
