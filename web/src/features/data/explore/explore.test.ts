import { describe, expect, it } from 'vitest'
import { classForDigit, classOrder, digitForClass } from './keymap'
import { boxSelect, clampSelection, clickSelect, emptySelection, moveSelect, selectAll, selectedList, toggleSelect } from './selection'
import { atlasCellFor, atlasCellRect, boxPositions, cellRect, contentHeight, gridLayout, moveFocusPos, pageOf, pagesToLoad, posAt, visibleRange } from './gridMath'

describe('selection model', () => {
  it('plain click replaces, ctrl toggles, shift ranges from the anchor', () => {
    let s = clickSelect(emptySelection, 5)
    expect(selectedList(s)).toEqual([5])
    s = clickSelect(s, 9, { mod: true })
    expect(selectedList(s)).toEqual([5, 9])
    s = clickSelect(s, 5, { mod: true })
    expect(selectedList(s)).toEqual([9])
    s = clickSelect(s, 12, { shift: true }) // anchor is 5 (last toggled), range 5..12
    expect(selectedList(s)).toEqual([5, 6, 7, 8, 9, 10, 11, 12])
    s = clickSelect(s, 2, { shift: true })
    expect(selectedList(s)).toEqual([2, 3, 4, 5])
    s = clickSelect(s, 20, { shift: true, mod: true })
    expect(selectedList(s)).toEqual([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
  })

  it('shift without an anchor behaves like a plain click', () => {
    expect(selectedList(clickSelect(emptySelection, 3, { shift: true }))).toEqual([3])
  })

  it('space toggles the focus cell; shift+arrow extends from the anchor', () => {
    let s = clickSelect(emptySelection, 4)
    s = toggleSelect(s, 7)
    expect(selectedList(s)).toEqual([4, 7])
    s = moveSelect(clickSelect(emptySelection, 10), 12, true)
    expect(selectedList(s)).toEqual([10, 11, 12])
    s = moveSelect(s, 8, true)
    expect(selectedList(s)).toEqual([8, 9, 10])
    const moved = moveSelect(s, 3, false)
    expect(selectedList(moved)).toEqual([8, 9, 10])
    expect(moved.focus).toBe(3)
  })

  it('select all, box (replace / additive) and clamp', () => {
    expect(selectedList(selectAll(4))).toEqual([0, 1, 2, 3])
    expect(selectAll(0).set.size).toBe(0)
    const base = clickSelect(emptySelection, 0).set
    expect(selectedList(boxSelect(base, [5, 6], false))).toEqual([5, 6])
    expect(selectedList(boxSelect(base, [5, 6], true))).toEqual([0, 5, 6])
    const c = clampSelection(selectAll(10), 4)
    expect(selectedList(c)).toEqual([0, 1, 2, 3])
    expect(clampSelection(selectAll(3), 0).focus).toBeNull()
  })
})

describe('atlas page / cell math', () => {
  it('maps a sample index to page and cell rect', () => {
    expect(pageOf(0)).toBe(0)
    expect(pageOf(255)).toBe(0)
    expect(pageOf(256)).toBe(1)
    expect(atlasCellRect(0, 32)).toEqual({ page: 0, index: 0, sx: 0, sy: 0, size: 32 })
    expect(atlasCellRect(17, 32)).toEqual({ page: 0, index: 17, sx: 32, sy: 32, size: 32 })
    expect(atlasCellRect(256 + 5, 64)).toEqual({ page: 1, index: 5, sx: 320, sy: 0, size: 64 })
    expect(atlasCellRect(511, 64, 16)).toEqual({ page: 1, index: 255, sx: 960, sy: 960, size: 64 })
    // a short last page keeps the server's reduced column count
    expect(atlasCellRect(2, 32, 3)).toEqual({ page: 0, index: 2, sx: 64, sy: 0, size: 32 })
  })

  it('chooses crisp native cells for small images and caps big ones', () => {
    expect(atlasCellFor(32, 'S')).toBe(32)
    expect(atlasCellFor(64, 'L')).toBe(64)
    expect(atlasCellFor(224, 'S')).toBe(64)
    expect(atlasCellFor(224, 'L')).toBe(128)
    expect(atlasCellFor(null, 'M')).toBe(96)
  })

  it('loads visible pages first, then one page of overscan', () => {
    expect(pagesToLoad(0, 100, 10000)).toEqual([0, 1])
    expect(pagesToLoad(300, 600, 10000)).toEqual([1, 2, 3, 0])
    expect(pagesToLoad(300, 600, 10000)).toContain(3)
    expect(pagesToLoad(9900, 9999, 10000)).toEqual([38, 39, 37])
    expect(pagesToLoad(0, -1, 0)).toEqual([])
  })
})

describe('grid layout', () => {
  const l = gridLayout(500, 56, 1000) // pitch 62, pad 12 -> floor((500 - 24 + 6) / 62) = 7 cols
  it('derives columns, rows and content height', () => {
    expect(l.cols).toBe(7)
    expect(l.rows).toBe(Math.ceil(1000 / 7))
    expect(contentHeight(l)).toBe(l.rows * 62 - 6 + 24)
  })

  it('hit-tests cells, gaps and the tail', () => {
    const r = cellRect(l, 9)
    expect(posAt(l, r.x + 1, r.y + 1)).toBe(9)
    expect(posAt(l, r.x + r.w + 2, r.y + 1)).toBe(-1) // in the gap
    expect(posAt(l, l.padX - 2, 2)).toBe(-1) // padding
    const tail = gridLayout(500, 56, 10)
    const r2 = cellRect({ ...tail, total: 10 }, 12)
    expect(posAt(tail, r2.x + 1, r2.y + 1)).toBe(-1) // past the last sample
  })

  it('finds the visible range', () => {
    expect(visibleRange(l, 0, 200)).toEqual([0, 4 * 7 - 1])
    expect(visibleRange(l, 62 * 10 + 12, 100)[0]).toBe(70)
    expect(visibleRange(gridLayout(500, 56, 0), 0, 100)).toEqual([0, -1])
  })

  it('box select picks every intersecting cell', () => {
    const a = cellRect(l, 8)
    const b = cellRect(l, 17) // row 2 col 3
    const hit = boxPositions(l, { x: a.x + 10, y: a.y + 10 }, { x: b.x + 10, y: b.y + 10 })
    expect(hit).toEqual([8, 9, 10, 15, 16, 17])
    // dragging backwards gives the same set
    expect(boxPositions(l, { x: b.x + 10, y: b.y + 10 }, { x: a.x + 10, y: a.y + 10 })).toEqual(hit)
    // a rectangle in a gap only touches what it overlaps
    expect(boxPositions(l, { x: l.padX + 56 + 1, y: 12 }, { x: l.padX + 56 + 3, y: 14 })).toEqual([])
    expect(boxPositions(l, { x: 0, y: 0 }, { x: 5, y: 5 })).toEqual([])
  })

  it('moves the focus by arrows', () => {
    expect(moveFocusPos(l, null, 1, 0)).toBe(0)
    expect(moveFocusPos(l, 3, 1, 0)).toBe(4)
    expect(moveFocusPos(l, 3, 0, 1)).toBe(10)
    expect(moveFocusPos(l, 3, 0, -1)).toBe(3)
    expect(moveFocusPos(l, 0, -1, 0)).toBe(0)
    expect(moveFocusPos(l, 999, 1, 0)).toBe(999)
  })
})

describe('keyboard relabel mapping', () => {
  const order = classOrder({ sad: 3, happy: 5, unknown: 1, cognitive_p1: 2 })
  it('orders classes alphabetically and binds digits', () => {
    expect(order).toEqual(['cognitive_p1', 'happy', 'sad', 'unknown'])
    expect(classForDigit(order, 1)).toBe('cognitive_p1')
    expect(classForDigit(order, 4)).toBe('unknown')
    expect(classForDigit(order, 5)).toBeNull()
    expect(classForDigit(order, 0)).toBeNull()
    expect(digitForClass(order, 'sad')).toBe(3)
    expect(digitForClass(order, 'nope')).toBeNull()
  })

  it('stops at nine classes', () => {
    const many = classOrder(Object.fromEntries(Array.from({ length: 12 }, (_, i) => [`c${String(i).padStart(2, '0')}`, 1])))
    expect(classForDigit(many, 9)).toBe('c08')
    expect(classForDigit(many, 10)).toBeNull()
    expect(digitForClass(many, 'c09')).toBeNull()
  })
})
