import type { APIRequestContext, Page } from '@playwright/test'
import { expect, test, waitReady } from './fixtures.ts'
import { buildBenchmark, detail, endEvolutions, PIPELINE, removePipeline, startEvolution, waitDetail } from './evolve-fixture.ts'

test.describe.configure({ mode: 'serial' })

test.afterAll(async ({ request, baseURL }) => {
  removePipeline()
  await endEvolutions(baseURL!)
  for (const id of created) await request.delete(`${baseURL}/api/vision/tabs/${id}`)
})
const created: string[] = []

const tabCount = async (req: APIRequestContext, base: string) => (await (await req.get(`${base}/api/vision/tabs`)).json()).tabs.length as number

async function openEvolve(page: Page): Promise<void> {
  await page.goto('/vision')
  await page.waitForURL(/\/vision\/\w+/)
  await expect(page.getByTestId('vision-toolbar')).toBeVisible()
  if (!(await page.getByTestId('evolve').isVisible())) await page.getByRole('radio', { name: /Evolve/ }).click()
  await expect(page.getByTestId('evolve')).toBeVisible()
}
const num = async (page: Page, name: string, v: string) => {
  const f = page.getByRole('textbox', { name, exact: true })
  await f.fill(v)
  await f.press('Enter')
}
/** Toasts sit bottom-right over the action buttons for a few seconds: let them go before clicking there. */
const quiet = (page: Page) => expect(page.locator('[data-sonner-toast]')).toHaveCount(0, { timeout: 15_000 })
const genOf = async (page: Page) => Number(/gen (\d+)\//.exec((await page.getByTestId('evolve-gen').textContent()) ?? '')?.[1] ?? 0)

test('evolve: build a benchmark, run, pause with a pending state, keep the selection, stop', async ({ page, baseURL }) => {
  await endEvolutions(baseURL!)
  await openEvolve(page)
  await expect(page.getByTestId('evolve-start')).toBeDisabled() // no benchmark yet
  await num(page, 'Samples', '120')
  await page.getByTestId('evolve-build').click()
  await expect(page.getByTestId('evolve-packs').locator('[data-selected]')).toHaveCount(1, { timeout: 60_000 })
  await expect(page.getByTestId('evolve-start')).toBeEnabled()
  await num(page, 'Population', '20')
  await num(page, 'Generations', '500')
  await page.getByTestId('evolve-start').click()
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'running')
  await expect(page.getByTestId('evolve-chart-fitness')).toHaveAttribute('data-points', /^[3-9]|\d\d/, { timeout: 60_000 })
  await expect(page.getByTestId('evolve-scatter')).not.toHaveAttribute('data-points', '0')
  await expect(page.getByTestId('evolve-candidates').getByRole('row')).not.toHaveCount(1)
  await expect(page.getByTestId('evolve-preview').locator('[data-stream]')).toHaveAttribute('data-ready', '1', { timeout: 30_000 })

  // pause: the request is held back so the pending state is visible; the server pauses only after in-flight candidates finish
  await page.route('**/api/evolve/*/pause', async (route) => {
    await new Promise((r) => setTimeout(r, 1200))
    await route.continue()
  })
  await page.getByTestId('evolve-pause').click()
  await expect(page.getByTestId('evolve-pause')).toHaveText('Pausing…')
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'pausing')
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'paused', { timeout: 20_000 })
  await expect(page.getByTestId('evolve-pause')).toHaveText('Resume')
  await page.unroute('**/api/evolve/*/pause')
  await page.getByTestId('evolve-pause').click()
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'running', { timeout: 20_000 })

  // pick a candidate in the population list; a new generation must not move the selection
  await page.getByRole('radio', { name: /^Population/ }).click()
  const row = page.getByTestId('evolve-candidates').getByRole('row').nth(3)
  const id = (await row.locator('td').first().textContent())!.replace('◆', '').trim()
  await row.click()
  await expect(page.getByTestId('evolve-actions')).toContainText(`#${id}`)
  const g0 = await genOf(page)
  await expect.poll(() => genOf(page), { timeout: 60_000 }).toBeGreaterThan(g0 + 1)
  await expect(page.getByTestId('evolve-actions')).toContainText(`#${id}`)
  await expect(page.getByTestId('evolve-actions')).toContainText('Candidate')

  await page.getByTestId('evolve-stop').click()
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'stopped', { timeout: 30_000 })
  await expect(page.getByTestId('evolve-stop')).toBeDisabled()
})

test('evolve: a hard cancel mid-generation shows the partial result', async ({ page, baseURL }) => {
  await endEvolutions(baseURL!)
  const bench = await buildBenchmark(baseURL!)
  const job = await startEvolution(baseURL!, bench, 500, 40)
  await waitDetail(baseURL!, job, (d) => d.generation >= 1 && d.gen_done >= 6)
  await openEvolve(page)
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', /running/)
  await page.getByTestId('evolve-more').click()
  await page.getByRole('menuitem', { name: 'Hard cancel' }).click()
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'cancelled', { timeout: 30_000 })
  expect((await detail(baseURL!, job)).champion).not.toBeNull()
  await expect(page.getByTestId('evolve-partial')).toBeVisible() // cancelled with six candidates of the generation done
})

test('evolve: candidate actions (new tab, replace, C++, save)', async ({ page, request, baseURL }) => {
  test.setTimeout(150_000)
  await endEvolutions(baseURL!)
  await openEvolve(page)
  // the cancelled session of the previous test is followed after the reload; it has a champion
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'cancelled')
  const n0 = await tabCount(request, baseURL!)

  // a full tab list is explained, with a way out
  await page.route('**/to-vision', async (route) => {
    await route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: '12 tabs are open; close one or replace an existing tab' }) })
  })
  await page.getByTestId('evolve-to-new-tab').click()
  await expect(page.getByText('12 tabs are open')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Replace a tab…' })).toBeVisible()
  await page.unroute('**/to-vision')

  // the default is a NEW tab
  await page.getByTestId('evolve-to-new-tab').click()
  await expect.poll(() => tabCount(request, baseURL!)).toBe(n0 + 1)
  const tabs = (await (await request.get(`${baseURL}/api/vision/tabs`)).json()).tabs as { id: string; name: string }[]
  const fresh = tabs[tabs.length - 1]
  created.push(fresh.id)
  expect(fresh.name).toMatch(/^Evolved g/)
  const g = (await (await request.get(`${baseURL}/api/vision/tabs/${fresh.id}`)).json()) as { graph: { nodes: unknown[] }; rev: number }
  expect(g.graph.nodes.length).toBeGreaterThan(1)

  // replacing is explicit: pick the tab, confirm. A 409 explains that the tab changed and overwrites nothing.
  await page.getByTestId('evolve-to-replace').click()
  await expect(page.getByRole('dialog', { name: 'Replace a Vision tab' })).toBeVisible()
  await page.getByTestId('evolve-replace-tabs').getByRole('button', { name: fresh.name, exact: true }).click()
  await page.route('**/to-vision', async (route) => {
    await route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'revision moved' }) })
  })
  await page.getByTestId('evolve-replace-go').click()
  await page.getByRole('button', { name: 'Replace tab', exact: true }).click()
  await expect(page.getByTestId('evolve-replace-problem')).toContainText('changed')
  await expect(page.getByTestId('evolve-replace-problem')).toHaveAttribute('data-kind', 'stale')
  await page.unroute('**/to-vision')
  const rev0 = ((await (await request.get(`${baseURL}/api/vision/tabs/${fresh.id}`)).json()) as { rev: number }).rev
  await page.getByTestId('evolve-replace-go').click()
  await page.getByRole('button', { name: 'Replace tab', exact: true }).click()
  await expect(page.getByText(/Replaced ".*" with the candidate/)).toBeVisible()
  const rev1 = ((await (await request.get(`${baseURL}/api/vision/tabs/${fresh.id}`)).json()) as { rev: number }).rev
  expect(rev1).toBeGreaterThan(rev0)
  expect(await tabCount(request, baseURL!)).toBe(n0 + 1)

  // C++ downloads
  await quiet(page)
  const dl = page.waitForEvent('download')
  await page.getByTestId('evolve-cpp').click()
  expect((await dl).suggestedFilename()).toMatch(/^evolved_.*\.cpp$/)

  // save asks before overwriting, then sends overwrite=true
  await quiet(page)
  await page.getByTestId('evolve-save').click()
  const name = page.getByRole('textbox', { name: 'Pipeline name' })
  await name.fill(PIPELINE)
  await page.getByTestId('evolve-save-go').click()
  await expect(page.getByText(new RegExp(`Saved .*${PIPELINE}`))).toBeVisible()
  await quiet(page)
  await page.getByTestId('evolve-save').click()
  await page.getByRole('textbox', { name: 'Pipeline name' }).fill(PIPELINE)
  await page.getByTestId('evolve-save-go').click()
  await expect(page.getByRole('heading', { name: 'Overwrite existing pipeline?' })).toBeVisible()
  await page.getByRole('button', { name: 'Cancel' }).click() // back to the name dialog, nothing written
  await expect(page.getByRole('textbox', { name: 'Pipeline name' })).toHaveValue(PIPELINE)
  await page.getByTestId('evolve-save-go').click()
  await page.getByRole('button', { name: 'Overwrite', exact: true }).click()
  await expect(page.getByText(new RegExp(`Saved .*${PIPELINE}`)).first()).toBeVisible()
})

test('evolve: replacing the tab open in the editor commits its pending edit first', async ({ page, request, baseURL }) => {
  await endEvolutions(baseURL!)
  const tabs = (await (await request.get(`${baseURL}/api/vision/tabs`)).json()).tabs as { id: string }[]
  const id = tabs[tabs.length - 1].id
  await page.goto(`/vision/${id}`)
  await expect(page.getByTestId('vision-canvas').locator('.react-flow__node').first()).toBeVisible({ timeout: 30_000 })
  await waitReady(page)
  // an unsaved edit (a drag) and straight on to Evolve
  const node = page.locator('.react-flow__node').first()
  const box = (await node.boundingBox())!
  await page.mouse.move(box.x + 30, box.y + 12)
  await page.mouse.down()
  await page.mouse.move(box.x + 60, box.y + 70, { steps: 5 })
  await page.mouse.up()
  await page.keyboard.press('e')
  await expect(page.getByTestId('evolve')).toBeVisible()
  await expect(page.getByTestId('evolve-status')).toBeVisible()
  await page.getByTestId('evolve-to-replace').click()
  await page.getByTestId('evolve-replace-go').click()
  await page.getByRole('button', { name: 'Replace tab', exact: true }).click()
  await expect(page.getByText(/Replaced ".*" with the candidate/)).toBeVisible()
  await page.keyboard.press('e') // back to the graph: it shows the candidate, and the editor is not stale
  await expect(page.getByTestId('vision-canvas')).toBeVisible()
  await expect(page.getByTestId('vision-save-status')).not.toHaveAttribute('data-status', 'error')
})

test('evolve: reload reattaches to the running evolution; a second start gets the busy notice', async ({ page, baseURL }) => {
  await endEvolutions(baseURL!)
  const bench = await buildBenchmark(baseURL!)
  const job = await startEvolution(baseURL!, bench, 500, 24)
  await page.goto('/vision')
  await page.waitForURL(/\/vision\/\w+/)
  await page.getByRole('radio', { name: /Evolve/ }).click()
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'running', { timeout: 20_000 })
  await page.reload()
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', 'running', { timeout: 20_000 })
  await expect(page.getByTestId('evolve-preview').locator('[data-stream]')).toHaveAttribute('data-stream', `evolve.preview:${job}`)
  // starting while one runs is refused by the server: show it and offer to follow
  await page.getByTestId('evolve-packs').locator('button').first().click()
  await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur())
  await page.route('**/api/evolve', async (route) => {
    if (route.request().method() !== 'POST') return route.continue()
    await route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'an evolution is already running; stop or cancel it first' }) })
  })
  // the start button is disabled while running, so use the palette command, which reports the same refusal
  await page.keyboard.press('Control+k')
  await page.getByPlaceholder(/Type a command/).fill('Evolve: start')
  await page.keyboard.press('Enter')
  await expect(page.getByText('an evolution is already running')).toBeVisible()
  await page.unroute('**/api/evolve')
  await endEvolutions(baseURL!)
})

test('evolve: an evicted benchmark asks for a rebuild', async ({ page, request, baseURL }) => {
  await endEvolutions(baseURL!)
  await openEvolve(page)
  await expect(page.getByTestId('evolve-packs').locator('li button').first()).toBeVisible()
  await page.getByTestId('evolve-packs').locator('li button').first().click()
  const list = (await (await request.get(`${baseURL}/api/evolve/benchmarks`)).json()).benchmarks as { id: string }[]
  const selected = await page.getByTestId('evolve-packs').locator('[data-selected] button').first().getAttribute('data-testid')
  const id = selected!.replace('evolve-pack-', '')
  expect(list.some((b) => b.id === id)).toBe(true)
  await request.delete(`${baseURL}/api/evolve/benchmarks/${id}`) // evicted behind the UI's back
  await page.getByTestId('evolve-start').click()
  await expect(page.getByTestId('evolve-start-notice')).toHaveAttribute('data-kind', 'rebuild')
  await expect(page.getByTestId('evolve-start-notice')).toContainText('Rebuild')
})

test('evolve: hotkeys are scoped to the Evolve view and the palette lists its commands', async ({ page }) => {
  await openEvolve(page)
  await page.keyboard.press('a') // Vision's "add node" must not fire here
  await expect(page.getByPlaceholder('Add node…')).toHaveCount(0)
  await page.keyboard.press('e')
  await expect(page.getByTestId('evolve')).toHaveCount(0)
  await page.keyboard.press('a')
  await expect(page.getByPlaceholder('Add node…')).toBeVisible()
  await page.keyboard.press('Escape')
  await page.keyboard.press('e')
  await expect(page.getByTestId('evolve')).toBeVisible()
  await page.keyboard.press('Control+k')
  await page.getByPlaceholder(/Type a command/).fill('Evolve:')
  await expect(page.getByRole('option', { name: /Evolve: build benchmark/ })).toBeVisible()
  await expect(page.getByRole('option', { name: /Evolve: pause or resume/ })).toHaveCount(0) // nothing running
})

test('evolve: a start refused with 409 shows the running evolution and offers to follow it', async ({ page, baseURL }) => {
  await endEvolutions(baseURL!)
  const bench = await buildBenchmark(baseURL!)
  await openEvolve(page)
  await page.getByTestId(`evolve-pack-${bench}`).click()
  await page.route('**/api/evolve', async (route) => {
    if (route.request().method() !== 'POST') return route.continue()
    await route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'an evolution is already running; stop or cancel it first' }) })
  })
  await page.getByTestId('evolve-start').click()
  await expect(page.getByTestId('evolve-start-notice')).toHaveAttribute('data-kind', 'busy')
  await page.unroute('**/api/evolve')
  const job = await startEvolution(baseURL!, bench, 500, 20) // another client started one meanwhile
  await page.getByTestId('evolve-follow-running').click()
  await expect(page.getByTestId('evolve-status')).toHaveAttribute('data-state', /running|starting/, { timeout: 20_000 })
  await expect(page.getByTestId('evolve-preview').locator('[data-stream]')).toHaveAttribute('data-stream', `evolve.preview:${job}`)
  await endEvolutions(baseURL!)
})
