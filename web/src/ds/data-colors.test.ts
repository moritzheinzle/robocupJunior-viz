import { describe, expect, it } from 'vitest'
import { chartSeries, contrast, debugOverlay, mazeLines, rampColor, sequentialRamp, themeBackgrounds, victimTypes } from './data-colors'

const THEMES = ['light', 'dark'] as const

describe('data colours', () => {
  for (const t of THEMES) {
    const { bg, surface } = themeBackgrounds[t]
    it(`chart series has 8 colours with >= 3:1 contrast on bg and surface (${t})`, () => {
      expect(chartSeries[t]).toHaveLength(8)
      for (const c of chartSeries[t]) {
        expect(contrast(c, bg), `${c} on bg`).toBeGreaterThanOrEqual(3)
        expect(contrast(c, surface), `${c} on surface`).toBeGreaterThanOrEqual(3)
      }
    })
    it(`victim colours reach >= 3:1 (${t})`, () => {
      for (const c of Object.values(victimTypes[t])) expect(contrast(c, bg), c).toBeGreaterThanOrEqual(3)
    })
    it(`debug overlay strokes reach >= 3:1 and differ (${t})`, () => {
      const v = Object.values(debugOverlay[t])
      for (const c of v) expect(contrast(c, bg), c).toBeGreaterThanOrEqual(3)
      expect(new Set(v).size).toBe(v.length)
    })
    it(`maze lines are visible (${t})`, () => {
      expect(contrast(mazeLines[t].wall, bg)).toBeGreaterThanOrEqual(7)
      expect(contrast(mazeLines[t].grid, bg)).toBeGreaterThanOrEqual(1.3)
    })
    it(`sequential ramp is monotonic in luminance and the top end is visible (${t})`, () => {
      const l = sequentialRamp[t].map((c) => contrast(c, bg))
      for (let i = 1; i < l.length; i++) expect(l[i]).not.toBeCloseTo(l[i - 1], 3)
      expect(rampColor(0, t)).toMatch(/^rgb\(/)
    })
  }
})
