import { rmSync } from 'node:fs'
import { join } from 'node:path'
import { request, type APIRequestContext, type Page } from '@playwright/test'
import { expect, test } from './fixtures.ts'
import { repoRoot } from './server.ts'

const SMALL = 'e2e_c5_small'
const BIG = 'e2e_c5_big'

interface Info {
  name: string
  rev: string
  count: number
  classes: Record<string, number>
}

async function generate(api: APIRequestContext, name: string, samples: number): Promise<void> {
  const patch = await api.patch('/api/settings', { data: { data: { generate: { mode: 'fast2d', out_dir: `datasets/${name}`, samples, seed: 7, append: false } } } })
  expect(patch.ok()).toBeTruthy()
  const start = await api.post('/api/data/generate')
  expect(start.ok()).toBeTruthy()
  const { id } = (await start.json()) as { id: string }
  await expect
    .poll(async () => ((await (await api.get(`/api/jobs/${id}`)).json()) as { state: string }).state, { timeout: 180_000, intervals: [500] })
    .toBe('succeeded')
}

const info = async (api: APIRequestContext, name: string): Promise<Info> => (await api.get(`/api/datasets/${name}`)).json()

let api: APIRequestContext
test.beforeAll(async () => {
  test.setTimeout(240_000)
  api = await request.newContext({ baseURL: process.env.RCJ_E2E_URL })
  await generate(api, SMALL, 60)
  await generate(api, BIG, 10000)
})
test.afterAll(async () => {
  await api?.dispose()
  for (const n of [SMALL, BIG]) rmSync(join(repoRoot, 'datasets', n), { recursive: true, force: true })
})

/** Viewport centre of the cell at filtered position `pos` (scrolled into view first when needed). */
async function cell(page: Page, pos: number): Promise<{ x: number; y: number }> {
  const g = page.getByTestId('explore-grid')
  const { cols, pitch, pad, padx } = await g.evaluate((el: HTMLElement) => ({ cols: Number(el.dataset.cols), pitch: Number(el.dataset.pitch), pad: Number(el.dataset.pad), padx: Number(el.dataset.padx) }))
  const box = (await g.boundingBox())!
  const cy = pad + Math.floor(pos / cols) * pitch + pitch / 2 - 3
  const top = await g.evaluate((el: HTMLElement) => el.scrollTop)
  return { x: box.x + padx + (pos % cols) * pitch + pitch / 2 - 3, y: box.y + cy - top }
}

const open = async (page: Page, name: string, total: number) => {
  await page.goto(`/data/explore?dataset=${name}`)
  const g = page.getByTestId('explore-grid')
  await expect(g).toHaveAttribute('data-total', String(total))
  await expect.poll(() => g.getAttribute('data-drawn').then(Number)).toBeGreaterThan(0)
  return g
}

test('explore: filter, select 3, relabel with a digit, undo, delete 1', async ({ page }) => {
  const before = await info(api, SMALL)
  const order = Object.keys(before.classes).sort((a, b) => a.localeCompare(b))
  expect(order.length).toBeGreaterThan(1)
  await open(page, SMALL, before.count)

  // class filter chip narrows the grid to that class
  const first = order[0]
  await page.getByTestId(`class-chip-${first}`).click()
  await expect(page.getByTestId('explore-total')).toContainText(String(before.classes[first]))
  await page.getByTestId(`class-chip-${first}`).click()
  await expect(page.getByTestId('explore-total')).toContainText(String(before.count))

  // select 3 with click + shift-click
  const labels = ((await (await api.get(`/api/datasets/${SMALL}/samples?limit=3`)).json()) as { samples: { label: string }[] }).samples.map((s) => s.label)
  const c0 = await cell(page, 0)
  await page.mouse.click(c0.x, c0.y)
  const c2 = await cell(page, 2)
  await page.keyboard.down('Shift')
  await page.mouse.click(c2.x, c2.y)
  await page.keyboard.up('Shift')
  await expect(page.getByTestId('explore-selected')).toHaveText('3 selected')
  await expect(page.getByTestId('explore-selection-summary')).toBeVisible()

  // relabel with the digit of a class none of the three has
  const target = order.find((c) => !labels.includes(c))!
  const digit = order.indexOf(target) + 1
  await page.keyboard.press(String(digit))
  await expect.poll(async () => (await info(api, SMALL)).classes[target]).toBe(before.classes[target] + 3)
  const after = await info(api, SMALL)
  expect(after.count).toBe(before.count)
  expect(after.rev).not.toBe(before.rev)

  // undo restores the previous labels
  await page.getByRole('button', { name: 'Undo' }).click()
  await expect.poll(async () => (await info(api, SMALL)).classes[target]).toBe(before.classes[target])

  // delete one sample with Del
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('explore-selection-bar')).toHaveCount(0)
  const c = await cell(page, 5)
  await page.mouse.click(c.x, c.y)
  await expect(page.getByTestId('explore-selected')).toHaveText('1 selected')
  await expect(page.getByTestId('explore-preview')).toBeVisible()
  await page.keyboard.press('Delete')
  await expect.poll(async () => (await info(api, SMALL)).count).toBe(before.count - 1)
  await expect(page.getByTestId('explore-grid')).toHaveAttribute('data-total', String(before.count - 1))
})

test('explore: keyboard focus, space and enter open the large view', async ({ page }) => {
  const g = await open(page, SMALL, (await info(api, SMALL)).count)
  await g.focus()
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('Space')
  await expect(page.getByTestId('explore-selected')).toHaveText('1 selected')
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('explore-large')).toBeVisible()
  await expect.poll(() => page.getByTestId('explore-large').evaluate((i: HTMLImageElement) => i.complete && i.naturalWidth)).toBeGreaterThan(0)
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('explore-large')).toHaveCount(0)
  // Ctrl+A selects everything in the filter, Esc clears
  await page.keyboard.press('Control+a')
  await expect(page.getByTestId('explore-selected')).toContainText('selected')
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('explore-selection-bar')).toHaveCount(0)
})

test('explore: a 10k-sample dataset scrolls without long tasks', async ({ page }) => {
  const g = await open(page, BIG, 10000)
  await page.evaluate(() => {
    const w = window as unknown as { __long: number[]; __frames: number[] }
    w.__long = []
    w.__frames = []
    new PerformanceObserver((l) => l.getEntries().forEach((e) => w.__long.push(e.duration))).observe({ entryTypes: ['longtask'] })
    let last = performance.now()
    const tick = (t: number) => {
      w.__frames.push(t - last)
      last = t
      requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  })
  const box = (await g.boundingBox())!
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  for (let i = 0; i < 60; i++) {
    await page.mouse.wheel(0, 240)
    await page.waitForTimeout(16)
  }
  for (let i = 0; i < 20; i++) {
    await page.mouse.wheel(0, -900)
    await page.waitForTimeout(16)
  }
  await expect.poll(() => g.getAttribute('data-drawn').then(Number)).toBeGreaterThan(0)
  const { long, frames } = await page.evaluate(() => {
    const w = window as unknown as { __long: number[]; __frames: number[] }
    return { long: w.__long, frames: w.__frames }
  })
  const sorted = [...frames].sort((a, b) => a - b)
  const p95 = sorted[Math.floor(sorted.length * 0.95)] ?? 0
  console.log(`scroll: ${frames.length} frames, p95 frame ${p95.toFixed(1)} ms, max ${Math.max(0, ...frames).toFixed(1)} ms, long tasks ${JSON.stringify(long)}`)
  expect(long.filter((d) => d > 50)).toEqual([])
})
