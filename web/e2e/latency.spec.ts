import { expect, test } from './fixtures.ts'

// Key to frame latency through the seq echo (`ack_input_seq` in the frame header). The numbers are logged, the
// bound is deliberately loose: this is a measurement, not a performance gate.
test('logs key to frame latency while driving', async ({ arena: page }) => {
  const box = (await page.getByTestId('viewport').boundingBox())!
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2) // hover: WASD scope
  const samples = await page.evaluate(async () => {
    const w = window as unknown as { __rcjLatency: number[] }
    w.__rcjLatency.length = 0
    for (let i = 0; i < 4; i++) {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'w', bubbles: true }))
      await new Promise((r) => setTimeout(r, 400))
      window.dispatchEvent(new KeyboardEvent('keyup', { key: 'w', bubbles: true }))
      await new Promise((r) => setTimeout(r, 250))
    }
    return [...w.__rcjLatency]
  })
  expect(samples.length).toBeGreaterThan(0)
  const sorted = [...samples].sort((a, b) => a - b)
  const median = sorted[Math.floor(sorted.length / 2)]
  console.log(`key->frame latency: n=${sorted.length} median=${median.toFixed(1)} ms min=${sorted[0].toFixed(1)} max=${sorted[sorted.length - 1].toFixed(1)}`)
  expect(median).toBeLessThan(1000)
})
