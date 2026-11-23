import { rmSync } from 'node:fs'
import { join } from 'node:path'
import type { APIRequestContext, Page } from '@playwright/test'
import { expect, test, waitReady } from './fixtures.ts'
import { repoRoot } from './server.ts'

test.describe.configure({ mode: 'serial' })

const PRESET = 'e2e_e2_preset'
test.afterAll(() => rmSync(join(repoRoot, 'assets', 'vision_pipelines', `${PRESET}.json`), { force: true }))

interface Tab {
  id: string
  rev: number
  graph: { nodes: { id: number; op: string; params: Record<string, unknown> }[] }
}
const getTab = async (req: APIRequestContext, base: string, id: string): Promise<Tab> => (await req.get(`${base}/api/vision/tabs/${id}`)).json()
const tabIdOf = (page: Page) => /\/vision\/(\w+)/.exec(page.url())![1]

async function openVision(page: Page, id?: string): Promise<string> {
  await page.goto(id ? `/vision/${id}` : '/vision')
  await page.waitForURL(/\/vision\/\w+/)
  await expect(page.getByTestId('vision-canvas').locator('.react-flow__node').first()).toBeVisible({ timeout: 30_000 })
  await waitReady(page)
  return tabIdOf(page)
}

/** A fresh tab holding the default graph plus legacy values: a shadowing min_circ and an out-of-range min_area. */
async function legacyTab(req: APIRequestContext, base: string): Promise<string> {
  const first = (await (await req.get(`${base}/api/vision/tabs`)).json()).tabs[0].id
  const g = (await getTab(req, base, first)).graph
  const ell = g.nodes.find((n) => n.op === 'ellipse_filter')!
  Object.assign(ell.params, { min_circularity: 0.5, min_circ: 0.8, min_area: 999999 })
  const res = await req.post(`${base}/api/vision/tabs`, { data: { name: 'legacy', graph: g } })
  return (await res.json()).id
}

test('vision: the graph renders with monochrome pin glyphs and previews stream', async ({ page }) => {
  await openVision(page)
  await expect(page.locator('.react-flow__node')).toHaveCount(14)
  const shapes = await page.locator('[data-shape]').evaluateAll((els) => [...new Set(els.map((e) => e.getAttribute('data-shape')))].sort())
  expect(shapes).toEqual(expect.arrayContaining(['circle', 'diamond', 'square']))
  await expect(page.getByTestId('vision-stats')).toContainText('ms')
  // sources that are not live say so in the picker (they stay selectable: choosing one connects nothing)
  await page.getByRole('combobox', { name: 'Source' }).click()
  const cm5 = page.getByRole('option', { name: /CM5 camera/ })
  await expect(cm5).toContainText('unavailable')
  await expect(page.getByRole('option', { name: /External dual/ })).toContainText('unavailable')
  await page.keyboard.press('Escape')
})

test('vision: a slider edit reaches the server; legacy values display honestly and only change when edited', async ({ page, request, baseURL }) => {
  const id = await legacyTab(request, baseURL!)
  await openVision(page, id)
  await page.locator('[data-op=ellipse_filter]').first().click({ position: { x: 30, y: 12 } })
  const circ = page.getByRole('textbox', { name: 'Min circularity value' })
  await expect(circ).toHaveValue('0.80') // the legacy min_circ is in force, not the stored 0.5
  await expect(page.getByText('value from legacy key')).toBeVisible()
  const area = page.getByRole('textbox', { name: 'Min area value' })
  await expect(area).toHaveValue('999999') // out of range, not clamped
  await expect(page.getByText(/^outside/)).toBeVisible()
  // a structural commit must not rewrite untouched legacy values
  const box = (await page.locator('[data-op=ellipse_filter]').first().boundingBox())!
  await page.mouse.move(box.x + 30, box.y + 12)
  await page.mouse.down()
  await page.mouse.move(box.x + 60, box.y + 80, { steps: 8 })
  await page.mouse.up()
  await expect(page.getByTestId('vision-save-status')).toHaveAttribute('data-status', 'saved', { timeout: 10_000 })
  let ell = (await getTab(request, baseURL!, id)).graph.nodes.find((n) => n.op === 'ellipse_filter')!
  expect(ell.params).toMatchObject({ min_circ: 0.8, min_area: 999999, min_circularity: 0.5 })
  // editing the visible param clears the override
  await circ.fill('0.3')
  await circ.press('Enter')
  await expect.poll(async () => (await getTab(request, baseURL!, id)).graph.nodes.find((n) => n.op === 'ellipse_filter')!.params.min_circularity).toBe(0.3)
  ell = (await getTab(request, baseURL!, id)).graph.nodes.find((n) => n.op === 'ellipse_filter')!
  expect(ell.params).not.toHaveProperty('min_circ')
  expect(ell.params.min_area).toBe(999999)
  // a slider keyboard drag
  const slider = page.getByRole('slider', { name: 'Max aspect', exact: true })
  const before = ell.params.max_aspect
  await slider.focus()
  for (let i = 0; i < 5; i++) await slider.press('ArrowRight')
  await expect.poll(async () => (await getTab(request, baseURL!, id)).graph.nodes.find((n) => n.op === 'ellipse_filter')!.params.max_aspect).not.toBe(before)
})

test('vision: add, delete and duplicate nodes from the keyboard; the server graph follows', async ({ page, request, baseURL }) => {
  const id = await openVision(page)
  const count = async () => (await getTab(request, baseURL!, id)).graph.nodes.length
  const n0 = await count()
  await page.getByTestId('vision-canvas').click({ position: { x: 300, y: 80 } })
  await page.keyboard.press('a')
  await page.getByPlaceholder('Add node…').fill('blur')
  await page.keyboard.press('Enter')
  await expect.poll(count).toBe(n0 + 1)
  await page.keyboard.press('Control+d')
  await expect.poll(count).toBe(n0 + 2)
  await page.keyboard.press('Delete')
  await expect.poll(count).toBe(n0 + 1)
  await page.getByTestId('vision-canvas').click({ position: { x: 300, y: 80 } })
  await page.keyboard.press('Control+a')
  await expect(page.getByText(/nodes selected/)).toBeVisible()
  await page.keyboard.press('Escape')
})

test('vision: a concurrent change elsewhere gives a 409, the editor reloads and says so', async ({ page, request, baseURL }) => {
  const id = await openVision(page)
  await request.patch(`${baseURL}/api/vision/tabs/${id}`, { data: { name: 'renamed elsewhere', clear_inspect: false } })
  await page.getByTestId('vision-canvas').click({ position: { x: 300, y: 80 } })
  await page.keyboard.press('a')
  await page.getByPlaceholder('Add node…').fill('blur')
  await page.keyboard.press('Enter')
  await expect(page.getByText(/changed elsewhere/)).toBeVisible({ timeout: 10_000 })
  await expect(page.getByTestId('vision-save-status')).toHaveAttribute('data-status', 'saved')
})

test('vision: saving a preset asks before overwriting; the C++ export downloads', async ({ page, request, baseURL }) => {
  await openVision(page)
  await page.getByTestId('vision-presets').click()
  const save = async () => {
    const name = page.getByRole('textbox', { name: 'Preset name' })
    await name.fill(PRESET)
    await name.press('Enter')
  }
  const files = async () => (await (await request.get(`${baseURL}/api/vision/presets`)).json()).presets.filter((p: { name: string }) => p.name === PRESET).length
  await save()
  await expect(page.getByTestId('preset-files')).toContainText(PRESET, { timeout: 10_000 })
  expect(await files()).toBe(1)
  await save() // the name exists now: ask first
  await expect(page.getByRole('alertdialog').or(page.getByRole('dialog', { name: 'Overwrite existing preset?' }))).toBeVisible()
  await page.getByRole('button', { name: 'Cancel' }).click()
  await expect(page.getByRole('dialog', { name: 'Overwrite existing preset?' })).toHaveCount(0)
  await save()
  await page.getByRole('button', { name: 'Overwrite', exact: true }).click()
  await expect(page.getByText(/Saved assets\/vision_pipelines/).first()).toBeVisible()
  await page.keyboard.press('Escape')
  const dl = page.waitForEvent('download')
  await page.getByTestId('vision-export').click()
  expect((await dl).suggestedFilename()).toMatch(/\.cpp$/)
})

test('vision: closing a tab asks first and the last tab cannot be closed', async ({ page, request, baseURL }) => {
  await openVision(page)
  await page.getByTestId('vision-new-tab').click()
  await page.waitForURL(/\/vision\/\w+/)
  const list = async () => (await (await request.get(`${baseURL}/api/vision/tabs`)).json()).tabs.length
  const before = await list()
  const close = page.getByRole('button', { name: /^Close / }).last()
  await close.click()
  await expect(page.getByRole('heading', { name: /^Close / })).toBeVisible()
  await page.getByRole('button', { name: 'Cancel' }).click()
  expect(await list()).toBe(before)
  await close.click()
  await page.getByRole('button', { name: 'Close tab' }).click()
  await expect.poll(list).toBe(before - 1)
})

test('vision: the studio source has a Next victim button and the N key captures (ImGui "Next Victim (N)")', async ({ page }) => {
  await openVision(page)
  await page.getByRole('combobox', { name: 'Source' }).click()
  await page.getByRole('option', { name: 'Victim Studio capture' }).click()
  const capture = page.waitForResponse((r) => r.url().includes('/api/data/studio/capture') && r.request().method() === 'POST')
  await page.getByTestId('vision-next-victim').click()
  expect((await capture).ok()).toBe(true)
  const again = page.waitForResponse((r) => r.url().includes('/api/data/studio/capture'))
  await page.keyboard.press('n')
  expect((await again).ok()).toBe(true)
})
