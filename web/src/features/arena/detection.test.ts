import { describe, expect, it } from 'vitest'
import { asDetection, overlayBoxes, type DetectionMeta } from './detection'

const meta: DetectionMeta = {
  kind: 'detection',
  cam: 'left',
  seq: 1,
  w: 640,
  h: 480,
  boxes: [
    { x0: 100, y0: 0, x1: 200, y1: 60, label: '', conf: 0 },
    { x0: 300, y0: 200, x1: 340, y1: 260, label: 'sad', conf: 0.5 },
  ],
  label: 'happy',
  conf: 0.92,
  ms: 3,
}

describe('detection overlay mapping', () => {
  it('scales detector pixels to the frame and labels boxes', () => {
    const [a, b] = overlayBoxes(meta, { w: 1280, h: 960 })
    expect(a).toMatchObject({ x: 200, y: 0, w: 200, h: 120, text: 'happy 92%' })
    expect(a.labelY).toBe(133) // flipped below the box at the top edge
    expect(b).toMatchObject({ x: 600, y: 400, text: 'sad 50%', labelY: 395 })
  })

  it('ignores foreign meta', () => {
    expect(asDetection(null)).toBeNull()
    expect(asDetection({ kind: 'roi' })).toBeNull()
    expect(asDetection(meta)).toBe(meta)
  })
})
