import { test as base, expect, type Page } from '@playwright/test'
import { IDS, seedRuns } from './runs-fixture.ts'
import { rmSync } from 'node:fs'
import { join } from 'node:path'
import { repoRoot, startServer, type RunningServer } from './server.ts'
import { cleanup, startTinyTraining, waitJob } from './train-fixture.ts'

// Own server with a seeded runs dir, so the other specs never see these runs.
let server: RunningServer
base.describe.configure({ mode: 'serial' })
base.beforeAll(async () => {
  server = await startServer({ seed: seedRuns })
})
base.afterAll(async () => {
  cleanup()
  rmSync(join(repoRoot, 'datasets', 'e2e_runs_live'), { recursive: true, force: true })
  await server?.stop()
})
const test = base
const u = (p: string) => `${server.url}${p}`
const rows = (page: Page) => page.getByTestId('run-row')
const cancel = (id: string) => fetch(u(`/api/jobs/${id}/cancel`), { method: 'POST' })
/** A tiny Fast 2D dataset job: a new `dataset` run appears (and finishes) within a second or two. */
async function newDatasetRun(name: string): Promise<void> {
  const call = (method: string, path: string, body?: unknown) => fetch(u(path), { method, headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }).then((r) => r.json())
  await call('PATCH', '/api/settings', { data: { generate: { mode: 'fast2d', out_dir: `datasets/${name}`, samples: 40, size: 32, append: false } } })
  const job = await call('POST', '/api/data/generate')
  await waitJob(server.url, job.id)
}

test('list: virtualized, pages in on scroll, newest first', async ({ page }) => {
  await page.goto(u('/runs'))
  await expect(page.getByTestId('runs-count')).toHaveText('130 runs')
  const first = await rows(page).count()
  expect(first).toBeLessThan(40) // virtualized: far fewer DOM rows than runs
  await expect(rows(page).first()).toContainText('cnn lr 0.005')
  // keep scrolling to the end: each page that arrives extends the list
  await expect
    .poll(async () => {
      await page.locator('#runs-list').evaluate((el) => (el.scrollTop = el.scrollHeight))
      return page.getByText('deploy history 119').count()
    }, { timeout: 15_000 })
    .toBe(1)
  await expect(page.getByText('deploy history 119')).toBeVisible({ timeout: 10_000 })
})

test('filters live in the URL, search is debounced, tag chips filter', async ({ page }) => {
  await page.goto(u('/runs'))
  await expect(page.getByTestId('runs-list')).toBeVisible() // the screen is a lazy chunk: its hotkeys exist once it mounted
  await page.keyboard.press('/')
  await expect(page.getByRole('textbox', { name: 'Search runs' })).toBeFocused()
  await page.keyboard.type('lr 0.0')
  await expect(page).toHaveURL(/q=lr\+0\.0|q=lr%200\.0/)
  await expect(rows(page)).toHaveCount(4) // three trainings and the eval of lr 0.02
  await page.reload()
  await expect(page.getByRole('textbox', { name: 'Search runs' })).toHaveValue('lr 0.0')
  await expect(rows(page)).toHaveCount(4)
  await page.getByRole('button', { name: 'Clear filters' }).click()
  await expect(page).toHaveURL(/\/runs$/)
  await page.getByRole('combobox', { name: 'Kind' }).click()
  await page.getByRole('option', { name: 'deploy', exact: true }).click()
  await expect(page).toHaveURL(/kind=deploy/)
  await expect(page.getByTestId('runs-count')).toHaveText('31 runs')
  await page.getByRole('button', { name: 'Clear filters' }).click()
  await page.getByRole('combobox', { name: 'Status' }).click()
  await page.getByRole('option', { name: 'cancelled' }).click()
  await expect(rows(page)).toHaveCount(1)
  await page.goto(u('/runs?tag=lr-sweep'))
  await expect(page.getByTestId('runs-count')).toHaveText('3 runs')
})

test('compare: at most four ticks, URL-addressable, four distinguishable styles', async ({ page }) => {
  await page.goto(u('/runs?tag=cnn'))
  await expect(rows(page)).toHaveCount(2)
  await page.goto(u('/runs?q=cnn'))
  await expect(rows(page)).toHaveCount(4)
  const boxes = page.getByRole('checkbox')
  for (let i = 0; i < 4; i++) await boxes.nth(i).check()
  await page.getByRole('button', { name: 'Clear filters' }).click() // the ticks survive filter changes; with four ticked, every other row is locked
  await expect(page.getByTestId('runs-compare')).toContainText('(4)')
  await expect(page.locator('input[type=checkbox]:not(:checked)').first()).toBeDisabled()
  await page.getByTestId('runs-compare').click()
  await expect(page).toHaveURL(/\/runs\/compare\?ids=[^&]+,[^&]+,[^&]+,[^&]+$/)
  await expect(page.getByTestId('compare-run')).toHaveCount(4)
  await expect(page.getByTestId('cchart-val_loss')).toBeVisible()
  // legend swatches: four distinct line styles + markers
  const sigs = await page.getByTestId('cchart-val_loss').locator('svg').evaluateAll((els) => els.map((e) => [...e.querySelectorAll('line')].map((l) => l.getAttribute('stroke-dasharray') + '|' + l.getAttribute('stroke-width') + '|' + l.getAttribute('stroke')).join() + e.innerHTML.replace(/<line[^>]*>/, '').length))
  expect(new Set(sigs).size).toBe(4)
  // null val_loss values are gaps, not zeros: the second run has nulls
  await page.reload()
  await expect(page.getByTestId('cchart-val_loss')).toBeVisible()
  const sharp = await page.locator('[data-testid=cchart-val_loss] canvas').first().evaluate((c: HTMLCanvasElement) => c.width >= c.clientWidth * (window.devicePixelRatio || 1) - 1)
  expect(sharp).toBe(true)
})

test('compare: only differences by default, toggle shows all, mixed kinds and downsampling are called out', async ({ page }) => {
  await page.goto(u(`/runs/compare?ids=${IDS.a},${IDS.b}`))
  const diff = page.getByTestId('config-diff')
  await expect(diff).toBeVisible()
  await expect(diff.getByTestId('diff-row').first()).toHaveAttribute('data-differs', '1')
  const only = await diff.getByTestId('diff-row').count()
  expect(only).toBeGreaterThan(0)
  await expect(diff.getByText('epochs', { exact: true })).toHaveCount(0) // equal in both: hidden
  await diff.getByRole('switch', { name: 'Only differences' }).click()
  await expect(page).toHaveURL(/diff=all/)
  await expect(diff.getByText('epochs', { exact: true })).toBeVisible()
  expect(await diff.getByTestId('diff-row').count()).toBeGreaterThan(only)
  await expect(diff.getByText('absent').first()).toBeVisible() // optimizer only in b
  // mixed kinds + downsample
  await page.goto(u(`/runs/compare?ids=${IDS.evolve},${IDS.long},${IDS.a}`))
  await expect(page.getByTestId('mixed-kinds')).toBeVisible()
  await page.getByRole('combobox', { name: 'Event' }).click()
  await page.getByRole('option', { name: 'generation', exact: true }).click()
  await expect(page.getByTestId('downsampled-note')).toContainText('of 700')
  await expect(page.getByTestId('missing-event')).toBeVisible()
  // x axis picker round-trips through the URL
  await page.getByRole('combobox', { name: 'X axis' }).click()
  await page.getByRole('option', { name: 'index', exact: true }).click()
  await expect(page).toHaveURL(/x=index/)
})

test('detail: metrics, summary, lineage with a missing parent, git', async ({ page }) => {
  await page.goto(u(`/runs/${IDS.a}`))
  await expect(page.getByTestId('run-detail')).toHaveAttribute('data-status', 'succeeded')
  await expect(page.getByTestId('chart-loss')).toHaveAttribute('data-points', '24')
  await expect(page.getByTestId('run-metrics')).toHaveAttribute('data-event', 'epoch')
  await expect(page.getByTestId('lineage')).toContainText('cnn lr 0.02') // child
  await expect(page.getByText('abc123def456')).toBeVisible()
  await page.getByRole('button', { name: 'Config' }).click()
  await expect(page.getByTestId('run-config')).toContainText('model.width')
  await page.goto(u(`/runs/${IDS.orphan}`))
  await expect(page.getByTestId('run-ref-missing')).toContainText('2026-09-01T00-00-00_train_gone')
  await page.goto(u(`/runs/${IDS.b}`))
  await expect(page.getByTestId('lineage').getByRole('link', { name: 'cnn baseline' })).toBeVisible()
  // the null val_loss rows are gaps: the chart still has all 24 x positions
  await expect(page.getByTestId('chart-loss')).toHaveAttribute('data-points', '24')
})

test('artifacts: json/text/image preview, html and svg are download-only and never rendered', async ({ page }) => {
  const dialogs: string[] = []
  page.on('dialog', (d) => {
    dialogs.push(d.message())
    void d.dismiss()
  })
  await page.goto(u(`/runs/${IDS.a}`))
  const art = page.getByTestId('artifacts')
  await expect(art.getByTestId('artifact-row')).toHaveCount(6)
  await art.getByRole('button', { name: 'Preview confusion.json' }).click()
  await expect(art.getByTestId('artifact-text')).toContainText('"matrix"')
  await art.getByRole('button', { name: 'Close preview of confusion.json' }).click()
  await art.getByRole('button', { name: 'Preview report.txt' }).click()
  await expect(art.getByTestId('artifact-text')).toContainText('<script>alert(1)</script>')
  expect(await art.locator('script').count()).toBe(0)
  await art.getByRole('button', { name: 'Preview preview.png' }).click()
  await expect(art.getByTestId('artifact-image')).toBeVisible()
  await expect.poll(() => art.getByTestId('artifact-image').evaluate((i: HTMLImageElement) => i.complete && i.naturalWidth)).toBe(96) // visible before decoded
  await expect(art.getByRole('button', { name: /Preview page.html/ })).toHaveCount(0)
  await expect(art.getByRole('button', { name: /Preview plot.svg/ })).toHaveCount(0)
  await expect(art.getByRole('button', { name: /Preview model.onnx/ })).toHaveCount(0)
  const [dl] = await Promise.all([page.waitForEvent('download'), art.getByRole('link', { name: 'Download model.onnx' }).click()])
  expect(dl.suggestedFilename()).toBe('model.onnx')
  const res = await fetch(u(`/api/runs/${IDS.a}/artifacts/page.html`))
  expect(res.headers.get('content-disposition')).toContain('attachment')
  expect(dialogs).toEqual([])
})

test('edit: server validation errors are shown, a valid tag and notes save', async ({ page }) => {
  await page.goto(u(`/runs/${IDS.c}`))
  const form = page.getByTestId('run-edit')
  await form.getByRole('textbox', { name: 'Add tag' }).fill('x'.repeat(41))
  await form.getByRole('textbox', { name: 'Add tag' }).press('Enter')
  await form.getByTestId('run-save').click()
  await expect(form.getByTestId('run-edit-error')).toContainText('1-40 characters')
  await form.getByRole('button', { name: `Remove tag ${'x'.repeat(41)}` }).click()
  await form.getByRole('textbox', { name: 'Add tag' }).fill('e2e-tag')
  await form.getByRole('textbox', { name: 'Add tag' }).press('Enter')
  await form.getByRole('textbox', { name: 'Run notes' }).fill('edited by e2e')
  await form.getByTestId('run-save').click()
  await expect(form.getByTestId('run-edit-error')).toHaveCount(0)
  await expect.poll(async () => (await (await fetch(u(`/api/runs/${IDS.c}`))).json()).tags).toContain('e2e-tag')
  expect((await (await fetch(u(`/api/runs/${IDS.c}`))).json()).notes).toBe('edited by e2e')
})

test('delete: confirm, then a second confirm listing dependents before force', async ({ page }) => {
  await page.goto(u(`/runs/${IDS.a}`)) // b and others list a as parent
  await page.getByTestId('run-delete').click()
  await page.getByTestId('run-delete-confirm').click()
  const deps = page.getByTestId('run-dependents')
  await expect(deps).toContainText(IDS.b)
  expect((await fetch(u(`/api/runs/${IDS.a}`))).status).toBe(200) // nothing deleted yet
  await page.getByTestId('run-delete-force').click()
  await expect(page).toHaveURL(/\/runs$/)
  expect((await fetch(u(`/api/runs/${IDS.a}`))).status).toBe(404)
  // b now shows a as a missing parent
  await page.goto(u(`/runs/${IDS.b}`))
  await expect(page.getByTestId('run-ref-missing')).toContainText(IDS.a)
  // a run without dependents needs a single confirm
  await page.goto(u(`/runs/${IDS.d}`))
  await page.getByTestId('run-delete').click()
  await page.getByTestId('run-delete-confirm').click()
  await expect(page).toHaveURL(/\/runs$/)
  expect((await fetch(u(`/api/runs/${IDS.d}`))).status).toBe(404)
})

test('delete: a run deleted elsewhere is handled (detail view and the delete request)', async ({ page }) => {
  await page.goto(u(`/runs/${IDS.failed}`))
  await expect(page.getByTestId('run-detail')).toBeVisible()
  await fetch(u(`/api/runs/${IDS.failed}`), { method: 'DELETE' })
  await expect(page.getByTestId('run-gone')).toBeVisible()
  await page.getByTestId('run-gone').click()
  await expect(page).toHaveURL(/\/runs$/)
  // the delete request itself answers 404 (deleted between the page load and the click): that counts as done
  await page.route('**/api/runs/*', (route) => (route.request().method() === 'DELETE' ? route.fulfill({ status: 404, contentType: 'application/json', body: '{"detail":"unknown run"}' }) : route.fallback()))
  await page.goto(u(`/runs/${IDS.cancelled}`))
  await page.getByTestId('run-delete').click()
  await page.getByTestId('run-delete-confirm').click()
  await expect(page).toHaveURL(/\/runs$/)
  await expect(page.getByText('This run was already deleted')).toBeVisible()
})

test('live: a running run streams metrics, cannot be deleted, and new runs arrive without moving the list @heavy', async ({ page }) => {
  test.setTimeout(240_000)
  const job = await startTinyTraining(server.url, 120)
  await page.goto(u('/runs?kind=train'))
  await expect(rows(page).first()).toContainText('running', { timeout: 30_000 })
  await rows(page).first().click()
  await expect(page.getByTestId('run-detail')).toHaveAttribute('data-status', 'running')
  await expect(page.getByTestId('run-delete')).toBeDisabled()
  await expect(page.getByTestId('run-metrics')).toHaveAttribute('data-live', '1')
  const pts = async () => Number((await page.getByTestId('chart-loss').getAttribute('data-points').catch(() => '0')) ?? 0)
  await expect.poll(pts, { timeout: 120_000 }).toBeGreaterThan(1)
  const before = await pts()
  await expect.poll(pts, { timeout: 60_000 }).toBeGreaterThan(before)
  await cancel(job.id)
  await expect(page.getByTestId('run-detail')).toHaveAttribute('data-status', 'cancelled', { timeout: 30_000 })
  await waitJob(server.url, job.id)
  // list: scrolled down, a new run must not shift the rows
  await page.goto(u('/runs'))
  const list = page.locator('#runs-list')
  await expect(rows(page).first()).toBeVisible()
  await list.evaluate((el) => (el.scrollTop = 400))
  await page.waitForTimeout(300)
  const probe = async () => (await rows(page).evaluateAll((els) => els.map((e) => ({ id: (e as HTMLElement).dataset.id, y: Math.round(e.getBoundingClientRect().top) })).filter((r) => r.y > 150)))[0]
  const a = await probe()
  await newDatasetRun('e2e_runs_live')
  await expect(page.getByTestId('runs-fresh')).toBeVisible({ timeout: 15_000 })
  expect(await probe()).toEqual(a)
  expect(await list.evaluate((el) => el.scrollTop)).toBe(400)
  await page.getByTestId('runs-fresh').click()
  await expect(page.getByTestId('runs-fresh')).toHaveCount(0)
  await expect(rows(page).first()).toContainText('e2e_runs_live')
})

test('keyboard: arrows move, Space ticks, c compares, Esc clears; other sections keep their keys', async ({ page }) => {
  await page.goto(u('/runs?tag=lr-sweep'))
  await expect(rows(page).first()).toBeVisible() // keys act on loaded rows
  await page.locator('#runs-list').focus()
  // the delete test leaves two lr-sweep runs: tick the first, move to the second
  await page.keyboard.press('Space')
  await page.keyboard.press('ArrowDown')
  await page.keyboard.press('Space')
  await expect(page.getByTestId('runs-compare')).toContainText('(2)')
  await page.keyboard.press('c')
  await expect(page).toHaveURL(/\/runs\/compare\?ids=/)
  await page.keyboard.press('d')
  await expect(page).toHaveURL(/diff=all/)
  await page.keyboard.press('u')
  await expect(page).toHaveURL(/\/runs\?tag=lr-sweep/)
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('runs-compare')).toBeDisabled()
  await page.keyboard.press('Control+k')
  await page.keyboard.type('latest run')
  await expect(page.getByRole('option', { name: /Open latest run/ })).toBeVisible()
})
