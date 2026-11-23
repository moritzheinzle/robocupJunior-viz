/**
 * Pointer gestures of the canvas tools. A `Session` lives from pointer-down to pointer-up; a whole drag is one undo
 * step (store.begin/end). All hit-testing goes through `hitTest`, drags are sampled so fast strokes never skip tiles.
 */
import type { View } from '../arena/map/draw'
import {
  defaultBump,
  defaultObstacle,
  hasWall,
  nextVictimId,
  tileAt,
  victimsOn,
  type Action,
} from './edit'
import { hitTest, rectCells, sampleSegment, victimAt, victimFraction, type Hit } from './hit'
import { NO_SELECTION, useMaze, type Tool } from './store'
import type { Cell, Edge, MazeDoc, Side } from './types'
import { makeVictim } from './victims'

export interface Mods {
  shift: boolean
  alt: boolean
}
export type Pt = [number, number]

type Mode = 'none' | 'cells' | 'edges' | 'victim' | 'marquee' | 'rect'

const st = () => useMaze.getState()
const doc = (): MazeDoc => st().hist!.present

export class Session {
  mode: Mode = 'none'
  marquee: { a: Cell; b: Cell } | null = null
  dragVictim: string | null = null
  private last: Pt
  private lastCell = ''
  private lastEdge = ''
  private value: boolean | null = null
  private moved = false
  private level: number
  readonly tool: Tool
  readonly inverse: boolean
  private view: () => View
  private mods: Mods

  constructor(tool: Tool, inverse: boolean, view: () => View, start: Pt, mods: Mods) {
    this.tool = tool
    this.inverse = inverse
    this.view = view
    this.mods = mods
    this.last = start
    this.level = st().level
  }

  private hit(p: Pt): Hit {
    const d = doc()
    return hitTest(this.view(), { cols: d.cols, rows: d.rows }, p[0], p[1])
  }

  private run(a: Action): void {
    st().dispatch(a)
  }

  /** Pointer pressed. Returns false when the tool ignores the click. */
  down(p: Pt): void {
    const s = st()
    const d = doc()
    const h = this.hit(p)
    const level = this.level
    const here: Cell = { col: h.col, row: h.row }
    const tool = this.tool

    if (tool === 'select') {
      const v = victimAt(this.view(), d.victims, level, p[0], p[1])
      if (v && !this.inverse) {
        s.begin()
        this.mode = 'victim'
        this.dragVictim = v.id
        s.select({ level, tiles: [], victim: v.id })
        return
      }
      if (h.inside) {
        this.mode = 'marquee'
        this.marquee = { a: here, b: here }
      } else if (!this.mods.shift) s.select({ ...NO_SELECTION, level })
      return
    }

    if (tool === 'wall') {
      if (!h.edge) return
      s.begin()
      this.mode = 'edges'
      this.value = this.inverse ? false : !hasWall(d, level, h.edge)
      this.edge(h.edge)
      return
    }

    if (tool === 'victim') {
      const v = victimAt(this.view(), d.victims, level, p[0], p[1])
      if (this.inverse) {
        const target = v ?? (h.inside ? victimsOn(d, level, h.col, h.row, h.side).at(-1) : undefined)
        if (target) {
          s.begin()
          this.run({ type: 'removeVictim', id: target.id })
          s.end()
        }
        return
      }
      if (v) {
        s.begin()
        this.mode = 'victim'
        this.dragVictim = v.id
        s.select({ level, tiles: [], victim: v.id })
        return
      }
      if (!h.inside) return
      const t = tileAt(d, level, h.col, h.row)
      if (!t || !t.walls[h.side]) return
      const id = nextVictimId(d)
      s.begin()
      this.run({ type: 'addVictim', victim: makeVictim(id, { level, col: h.col, row: h.row, side: h.side, x: victimFraction(h, h.side) }, { kind: s.victimKind, rings: s.rings.slice(0, s.ringCount) }) })
      this.mode = 'victim'
      this.dragVictim = id
      s.select({ level, tiles: [], victim: id })
      return
    }

    if (!h.inside) return

    if (tool === 'paint') {
      if (this.mods.alt && !this.inverse) {
        const t = tileAt(d, level, h.col, h.row)
        if (t && t.surface !== 'ramp') s.setSurface(t.surface)
        return
      }
      s.begin()
      if (this.mods.shift && !this.inverse) {
        this.mode = 'rect'
        this.marquee = { a: here, b: here }
        return
      }
      this.mode = 'cells'
      this.cell(here)
      return
    }

    if (tool === 'checkpoint') {
      const t = tileAt(d, level, h.col, h.row)
      this.value = this.inverse ? false : t?.surface !== 'silver'
      s.begin()
      this.mode = 'cells'
      this.cell(here)
      return
    }

    if (tool === 'erase') {
      s.begin()
      this.mode = 'cells'
      this.cell(here)
      return
    }

    if (tool === 'ramp') {
      const dx = h.fx - 0.5
      const dy = h.fy - 0.5
      const direction: Side = Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 'E' : 'W') : dy > 0 ? 'S' : 'N'
      s.begin()
      this.run(this.inverse ? { type: 'paint', level, cells: [here], surface: 'standard' } : { type: 'ramp', level, col: h.col, row: h.row, direction })
      s.end()
      return
    }

    if (tool === 'start') {
      if (this.inverse) return
      const same = d.start.col === h.col && d.start.row === h.row
      s.begin()
      this.run({ type: 'setStart', col: h.col, row: h.row, heading_deg: same ? (d.start.heading_deg + 90) % 360 : d.start.heading_deg })
      s.end()
      return
    }

    if (tool === 'feature') {
      const t = tileAt(d, level, h.col, h.row)
      if (!t) return
      const feat = s.feature
      if (feat === 'hazard' || feat === 'debris') {
        const flag = feat === 'hazard' ? 'hazard_zone' : 'debris'
        this.value = this.inverse ? false : !t[flag]
        s.begin()
        this.mode = 'cells'
        this.cell(here)
        return
      }
      s.begin()
      if (feat === 'bump') {
        const cur = t.speed_bump
        const next = this.inverse || cur?.orientation === 'N-S' ? null : cur ? defaultBump('N-S') : defaultBump('E-W')
        this.run({ type: 'setBump', level, cells: [here], bump: next })
      } else {
        // click inside an existing obstacle removes it, else a new one is placed under the pointer
        const idx = t.obstacles.findIndex((o) => Math.hypot(o.x - h.fx, o.y - h.fy) <= Math.max(0.12, o.radius_mm / d.settings.tile_size_mm))
        if (idx >= 0 || this.inverse) {
          if (idx >= 0) this.run({ type: 'removeObstacle', level, col: h.col, row: h.row, index: idx })
        } else {
          const snap = (v: number) => Math.round(v * 20) / 20
          this.run({ type: 'addObstacle', level, col: h.col, row: h.row, obstacle: defaultObstacle(snap(h.fx), snap(h.fy), feat) })
        }
      }
      s.end()
    }
  }

  private cell(c: Cell): void {
    const k = `${c.col},${c.row}`
    if (k === this.lastCell) return
    this.lastCell = k
    const s = st()
    const level = this.level
    switch (this.tool) {
      case 'paint':
        this.run({ type: 'paint', level, cells: [c], surface: this.inverse ? 'standard' : s.surface })
        break
      case 'checkpoint':
        this.run({ type: 'setCheckpoint', level, cells: [c], on: this.value ?? true })
        break
      case 'erase':
        this.run({ type: 'eraseTiles', level, cells: [c] })
        break
      case 'feature': {
        const flag = s.feature === 'hazard' ? 'hazard_zone' : 'debris'
        this.run({ type: 'setTileFlag', level, cells: [c], flag, value: this.value ?? true })
        break
      }
    }
  }

  private edge(e: Edge): void {
    const k = `${e.o}${e.col},${e.row}`
    if (k === this.lastEdge) return
    this.lastEdge = k
    this.run({ type: 'setEdge', level: this.level, edge: e, value: this.value ?? true })
  }

  move(p: Pt, mods: Mods): void {
    this.mods = mods
    if (this.mode === 'none') {
      this.last = p
      return
    }
    this.moved = true
    const step = Math.max(3, this.view().scale / 6)
    for (const q of sampleSegment(this.last, p, step)) {
      const h = this.hit(q)
      if (this.mode === 'cells' && h.inside) this.cell({ col: h.col, row: h.row })
      else if (this.mode === 'edges' && h.edge) this.edge(h.edge)
      else if (this.mode === 'marquee' || this.mode === 'rect') {
        if (this.marquee && h.inside) this.marquee = { a: this.marquee.a, b: { col: h.col, row: h.row } }
      } else if (this.mode === 'victim' && this.dragVictim && h.inside) {
        const t = tileAt(doc(), this.level, h.col, h.row)
        if (t?.walls[h.side]) this.run({ type: 'moveVictim', id: this.dragVictim, level: this.level, col: h.col, row: h.row, side: h.side, x: victimFraction(h, h.side) })
      }
    }
    this.last = p
  }

  /** Pointer released: commit the gesture. */
  up(): void {
    const s = st()
    const d = doc()
    if (this.mode === 'marquee' && this.marquee) {
      const cells = rectCells(this.marquee.a, this.marquee.b, d).filter((c) => tileAt(d, this.level, c.col, c.row))
      const prev = s.selection.level === this.level ? s.selection.tiles : []
      let tiles = cells
      if (this.mods.shift) {
        const seen = new Set(prev.map((c) => `${c.col},${c.row}`))
        // shift-click on a selected tile deselects it, shift-drag adds
        tiles = !this.moved && cells.length === 1 && seen.has(`${cells[0].col},${cells[0].row}`) ? prev.filter((c) => c.col !== cells[0].col || c.row !== cells[0].row) : [...prev, ...cells.filter((c) => !seen.has(`${c.col},${c.row}`))]
      }
      s.select({ level: this.level, tiles, victim: null })
    } else if (this.mode === 'rect' && this.marquee) {
      this.run({ type: 'paint', level: this.level, cells: rectCells(this.marquee.a, this.marquee.b, d), surface: s.surface })
    }
    this.marquee = null
    s.end()
  }
}

/** `inverse` is the right mouse button (erase / remove variant of the tool). */
export function startSession(tool: Tool, inverse: boolean, view: () => View, p: Pt, mods: Mods): Session {
  const sess = new Session(tool, inverse, view, p, mods)
  sess.down(p)
  return sess
}

