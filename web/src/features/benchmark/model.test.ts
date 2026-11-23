import { describe, expect, it } from 'vitest'
import { cellCount, foundText, matrixProblem, meanStd, NA, pct, timeText } from './model'

describe('matrix', () => {
  it('multiplies the selections', () => expect(cellCount(2, 3, 4)).toBe(24))
  it('explains empty and oversized selections', () => {
    expect(matrixProblem(0, 1, 1, 96)).toMatch(/at least one/)
    expect(matrixProblem(10, 4, 3, 96)).toMatch(/120 cells exceed the limit of 96/)
    expect(matrixProblem(2, 2, 2, 96)).toBeNull()
  })
})

describe('formatting', () => {
  it('shows n/a instead of 0 for missing values', () => {
    expect(pct(null)).toBe(NA)
    expect(pct(0)).toBe('0%')
    expect(meanStd({ mean: null, std: null, n: 0 }, 2)).toBe(NA)
    expect(foundText(0, 0)).toBe(NA)
  })
  it('mean with spread only over several cells', () => {
    expect(meanStd({ mean: 0.6, std: 0.2, n: 2 }, 2)).toBe('0.60 ± 0.20')
    expect(meanStd({ mean: 0.6, std: 0, n: 1 }, 2)).toBe('0.60')
  })
  it('keeps never-found victims visible next to the time', () => {
    expect(timeText(6, 1)).toBe('6.0 s (1 missed)')
    expect(timeText(6, 0)).toBe('6.0 s')
    expect(timeText(null, 2)).toBe('none found (2 missed)')
    expect(timeText(null, 0)).toBe(NA)
  })
})
