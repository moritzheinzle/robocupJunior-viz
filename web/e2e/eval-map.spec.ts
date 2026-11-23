import type { APIRequestContext, Page } from '@playwright/test'
import { expect, test } from './fixtures.ts'

const PIPE = 'assets/vision_pipelines/smiley_default.json'

async function resetEvalSettings(request: APIRequestContext, extra: Record<string, unknown> = {}) {
  const r = await request.patch('/api/settings', { data: { eval: { selected: null, max_sim_s: 120, speed: 0.28, cam_hz: 12, extra_combos: [], ...extra } } })
  expect(r.ok()).toBeTruthy()
}

async function openDrawer(page: Page) {
  await page.keyboard.press('e')
  const drawer = page.getByTestId('eval-drawer')
  await expect(drawer).toBeVisible()
  return drawer
}

async function setSeconds(page: Page, seconds: string) {
  const f = page.getByTestId('eval-drawer').getByRole('textbox', { name: 'Max time' })
  await f.fill(seconds)
  await f.press('Enter')
}

test('live map while running, final map afterwards and after a reload @heavy', async ({ arena: page, request }) => {
  await resetEvalSettings(request)
  const drawer = await openDrawer(page)
  await drawer.getByRole('button', { name: 'None', exact: true }).click()
  await drawer.getByRole('checkbox', { name: 'P1: Smiley Adaptive+Ellipse' }).check()
  await setSeconds(page, '40')
  await drawer.getByTestId('eval-run').click()

  const live = drawer.locator('[data-testid="eval-map"][data-final="0"]')
  await expect(live).toBeVisible({ timeout: 30_000 })
  await expect(live.getByTestId('eval-map-robot')).toBeVisible()
  await expect(live.locator('[data-visited="1"]').first()).toBeVisible({ timeout: 20_000 })
  // monochrome: the wall classes differ by stroke style, not colour
  await expect(live.getByTestId('legend-mapped')).toBeVisible()
  const dash = await live.getByTestId('legend-false').locator('line').evaluate((el) => getComputedStyle(el).strokeDasharray)
  const solid = await live.getByTestId('legend-mapped').locator('line').evaluate((el) => getComputedStyle(el).strokeDasharray)
  expect(dash).not.toBe('none')
  expect(solid).toBe('none')
  await drawer.getByTestId('eval-stop').click()
  await expect(drawer.getByTestId('eval-run')).toBeVisible({ timeout: 30_000 })

  // a short run to completion gives the final map
  await setSeconds(page, '6')
  await drawer.getByTestId('eval-run').click()
  await expect(drawer.getByTestId('eval-run')).toBeVisible({ timeout: 90_000 })
  const final = drawer.locator('[data-testid="eval-map"][data-final="1"]')
  await expect(final).toBeVisible({ timeout: 10_000 })
  await expect(final.getByTestId('eval-map-robot')).toHaveCount(0)
  await expect(final.locator('[data-wall="mapped"]').first()).toBeAttached()

  // tile click compares real and ToF walls
  await final.locator('rect[data-visited="1"]').first().click()
  await expect(final.getByTestId('eval-map-tile')).toContainText('real [')

  // reopening the finished run (new page load) still shows it from the stored artifact
  await page.reload()
  const again = page.getByTestId('eval-drawer')
  await expect(again).toBeVisible()
  await expect(again.locator('[data-testid="eval-map"][data-final="1"]')).toBeVisible({ timeout: 15_000 })

  // victims tab is still reachable
  await again.getByRole('radio', { name: 'Victims' }).click()
  await expect(again.getByText('Select a pipeline')).toBeVisible()
})

test('add a pipeline file and the active tab; unsafe paths are rejected; the list persists', async ({ arena: page, request }) => {
  await resetEvalSettings(request)
  const drawer = await openDrawer(page)
  const list = drawer.getByTestId('eval-combos')
  await expect(list.getByRole('checkbox').first()).toBeVisible()
  const before = await list.getByRole('checkbox').count()

  const input = drawer.getByRole('textbox', { name: 'Pipeline file' })
  await input.fill('../../etc/passwd')
  await input.press('Enter')
  await expect(page.getByText(/outside the allowed directories/i).first()).toBeVisible()
  await expect(list.getByRole('checkbox')).toHaveCount(before)

  await input.fill('assets/vision_pipelines/nope.json')
  await input.press('Enter')
  await expect(list.getByRole('checkbox')).toHaveCount(before)

  await input.fill(PIPE)
  await input.press('Enter')
  const file = list.getByRole('checkbox', { name: 'File: smiley_default' })
  await expect(file.last()).toBeChecked()
  await expect(list.getByRole('checkbox')).toHaveCount(before + 1)

  await drawer.getByTestId('eval-add-tab').click()
  await expect(list.getByRole('checkbox', { name: /^Tab: / })).toBeChecked()

  const s = await (await request.get('/api/settings')).json()
  expect(s.eval.extra_combos).toEqual([`file:${PIPE}`, expect.stringMatching(/^tab:/)])

  await page.reload()
  const d2 = page.getByTestId('eval-drawer')
  await expect(d2.getByTestId('eval-combos').getByRole('checkbox', { name: /^Tab: / })).toBeChecked()

  await d2.getByRole('button', { name: /^Remove File: smiley_default/ }).click()
  await expect(d2.getByTestId('eval-combos').getByRole('checkbox')).toHaveCount(before + 1)
  const s2 = await (await request.get('/api/settings')).json()
  expect(s2.eval.extra_combos).toHaveLength(1)
})

test('an evaluated tab is a snapshot: editing the tab during the run does not change the run @heavy', async ({ arena: page, request }) => {
  await resetEvalSettings(request)
  const tabs = await (await request.get('/api/vision/tabs')).json()
  const tabId = tabs.active as string
  const detail = async () => (await (await request.get(`/api/vision/tabs/${tabId}`)).json()) as { rev: number; graph: { nodes: { op: string; params: Record<string, unknown> }[] } }
  const clip = (d: Awaited<ReturnType<typeof detail>>) => d.graph.nodes.find((n) => n.op === 'clahe')!.params.clip_limit as number
  const d0 = await detail()
  const orig = clip(d0)

  const drawer = await openDrawer(page)
  await drawer.getByRole('button', { name: 'None', exact: true }).click()
  await drawer.getByTestId('eval-add-tab').click()
  const tabBox = drawer.getByTestId('eval-combos').getByRole('checkbox', { name: /^Tab: / })
  await expect(tabBox).toBeChecked()
  await setSeconds(page, '10')
  await drawer.getByTestId('eval-run').click()
  await expect(drawer.getByTestId('eval-stop')).toBeVisible()

  const changed = orig === 7.5 ? 6.5 : 7.5
  const g = structuredClone(d0.graph)
  g.nodes.find((n) => n.op === 'clahe')!.params.clip_limit = changed
  const put = await request.put(`/api/vision/tabs/${tabId}/graph`, { data: { graph: g, base_rev: d0.rev } })
  expect(put.ok()).toBeTruthy()

  await expect(drawer.getByTestId('eval-run')).toBeVisible({ timeout: 90_000 })
  expect(clip(await detail())).toBe(changed) // the tab keeps the edit
  const runs = await (await request.get('/api/runs?kind=eval')).json()
  const run = runs[0]
  expect(run.config.sources[0]).toMatchObject({ kind: 'tab', tab_id: tabId })
  const slug = run.summary.sources[0].slug as string
  const snap = await (await request.get(`/api/runs/${run.id}/artifacts/combos/${slug}/graph.json`)).json()
  expect(snap.nodes.find((n: { op: string }) => n.op === 'clahe').params.clip_limit).toBe(orig)

  // restore the tab for the other specs
  const cur = await detail()
  const g2 = structuredClone(cur.graph)
  g2.nodes.find((n) => n.op === 'clahe')!.params.clip_limit = orig
  await request.put(`/api/vision/tabs/${tabId}/graph`, { data: { graph: g2, base_rev: cur.rev } })
})

test('legacy localStorage form values move into the settings once, without overwriting saved ones @heavy', async ({ page, request }) => {
  await resetEvalSettings(request)
  await page.goto('/')
  await page.evaluate(() => localStorage.setItem('rcj.arena.eval', JSON.stringify({ open: true, selected: ['p5-canny-convexhull'], maxSimS: 33, speed: 0.3, camHz: 20 })))
  await page.goto('/arena')
  await expect(page.getByTestId('eval-drawer')).toBeVisible()
  await expect(page.getByTestId('eval-drawer').getByRole('textbox', { name: 'Max time' })).toHaveValue('33')
  await expect(page.getByTestId('eval-drawer').getByRole('checkbox', { name: 'P5: Canny+ConvexHull' })).toBeChecked()
  await expect.poll(async () => (await (await request.get('/api/settings')).json()).eval.cam_hz).toBe(20)
  const s = await (await request.get('/api/settings')).json()
  expect(s.eval).toMatchObject({ selected: ['p5-canny-convexhull'], speed: 0.3, cam_hz: 20 })
  expect(await page.evaluate(() => localStorage.getItem('rcj.arena.eval'))).toBeNull()

  // a second legacy value does not overwrite what the server already saved, and nothing is written back
  await page.evaluate(() => localStorage.setItem('rcj.arena.eval', JSON.stringify({ maxSimS: 77, camHz: 40 })))
  await page.goto('/arena')
  await expect(page.getByTestId('eval-drawer')).toBeVisible()
  await expect.poll(() => page.evaluate(() => localStorage.getItem('rcj.arena.eval'))).toBeNull()
  const s2 = await (await request.get('/api/settings')).json()
  expect(s2.eval).toMatchObject({ max_sim_s: 33, cam_hz: 20 })
  await setSeconds(page, '25')
  await expect.poll(async () => (await (await request.get('/api/settings')).json()).eval.max_sim_s).toBe(25)
  expect(await page.evaluate(() => localStorage.getItem('rcj.arena.eval'))).toBeNull()
  await resetEvalSettings(request)
})
