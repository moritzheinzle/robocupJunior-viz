import { centrePixel, expect, test, waitReady } from './fixtures.ts'

// The spike's canvas went black on resize: assigning canvas.width clears it and the server did not re-render an
// unchanged scene. The client must repaint the retained bitmap immediately; the server must force a frame.
const isBlack = (p: number[]) => p[3] === 0 || (p[0] === 0 && p[1] === 0 && p[2] === 0)

test('main canvas is never black 50 ms after a resize', async ({ arena: page }) => {
  expect(isBlack(await centrePixel(page, 'arena.main'))).toBe(false)
  const sizes = [
    [1100, 700],
    [900, 640],
    [1400, 900],
    [760, 560],
    [1280, 800],
  ]
  for (const [w, h] of sizes) {
    await page.setViewportSize({ width: w, height: h })
    await page.waitForTimeout(50)
    const px = await centrePixel(page, 'arena.main')
    expect(isBlack(px), `centre pixel ${px} after resize to ${w}x${h}`).toBe(false)
  }
  // ... and the server catches up with a frame at the new size
  await page.waitForTimeout(800)
  const cv = await page.evaluate(() => {
    const c = document.querySelector<HTMLCanvasElement>('[data-stream="arena.main"] canvas')!
    return { w: c.width, h: c.height, dpr: devicePixelRatio, cw: c.clientWidth, ch: c.clientHeight }
  })
  expect(Math.abs(cv.w - cv.cw * cv.dpr)).toBeLessThanOrEqual(1)
  expect(Math.abs(cv.h - cv.ch * cv.dpr)).toBeLessThanOrEqual(1)
  expect(isBlack(await centrePixel(page, 'arena.main'))).toBe(false)
})

test('toggling the camera strip resizes the viewport without going black', async ({ arena: page }) => {
  const toggle = page.getByRole('button', { name: 'Fisheye cameras' })
  for (let i = 0; i < 4; i++) {
    await toggle.click()
    await page.waitForTimeout(50)
    expect(isBlack(await centrePixel(page, 'arena.main')), `after toggle ${i + 1}`).toBe(false)
  }
  await waitReady(page)
  for (const k of ['arena.cam.left', 'arena.cam.right']) expect(isBlack(await centrePixel(page, k))).toBe(false)
})
