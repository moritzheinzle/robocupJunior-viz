import { test as base, expect } from '@playwright/test'
import { rmSync } from 'node:fs'
import { join } from 'node:path'
import { seedPipeline } from './pipeline-fixture.ts'
import { repoRoot, startServer, type RunningServer } from './server.ts'
import { waitJob } from './train-fixture.ts'

// A fresh server per test with a seeded, clean history (dataset -> train -> eval-model, no deploy): the state never depends on test order or on other specs.
let server: RunningServer
base.beforeEach(async () => {
  server = await startServer({ seed: seedPipeline })
})
base.afterEach(async () => {
  rmSync(join(repoRoot, 'datasets', 'e2e_pipeline'), { recursive: true, force: true })
  await server?.stop()
})
const test = base
const u = (p: string) => `${server.url}${p}`
const chip = (page: import('@playwright/test').Page, id: string) => page.getByTestId(`pipe-${id}`)

test('chips show the seeded state, navigate, and deploy is honestly empty', async ({ page }) => {
  await page.goto(u('/runs'))
  await expect(chip(page, 'sim')).toHaveAttribute('data-status', 'always')
  await expect(chip(page, 'data')).toHaveAttribute('data-status', 'fresh')
  await expect(chip(page, 'train')).toHaveAttribute('data-status', 'fresh')
  await expect(chip(page, 'eval')).toHaveAttribute('data-status', 'fresh')
  await expect(chip(page, 'deploy')).toHaveAttribute('data-status', 'none')

  await chip(page, 'train').click()
  await expect(page).toHaveURL(/\/train/)
  await chip(page, 'eval').click()
  await expect(page).toHaveURL(/\/train\/tester/)
  await chip(page, 'sim').click()
  await expect(page).toHaveURL(/\/arena/)
  await chip(page, 'data').click()
  await expect(page).toHaveURL(/\/data/)
  await chip(page, 'deploy').click()
  await expect(page).toHaveURL(/\/robot/)
  await page.getByRole('tab', { name: 'Deploy' }).click()
  await expect(page.getByTestId('deploy-status')).toContainText('no deploy runs yet')
  await expect(page.getByTestId('deploy-status')).not.toContainText('arrives')
})

test('a new dataset updates the chips live: train turns stale and the next-step link appears', async ({ page }) => {
  await page.goto(u('/data'))
  await expect(chip(page, 'train')).toHaveAttribute('data-status', 'fresh')
  await expect(page.getByTestId('pipe-next')).toHaveCount(0)

  const call = (method: string, path: string, body?: unknown) => fetch(u(path), { method, headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }).then((r) => r.json())
  await call('PATCH', '/api/settings', { data: { generate: { mode: 'fast2d', out_dir: 'datasets/e2e_pipeline', samples: 40, size: 32, append: false } } })
  const job = await call('POST', '/api/data/generate')
  await waitJob(server.url, job.id)

  // no reload: the chips follow the runs.changed event
  await expect(chip(page, 'train')).toHaveAttribute('data-status', 'stale')
  await expect(chip(page, 'data')).toHaveAttribute('data-status', 'fresh')
  await expect(chip(page, 'eval')).toHaveAttribute('data-status', 'fresh') // eval descends from the (unchanged) newest train
  await expect(page.getByTestId('pipe-next')).toHaveText('Update: Train')
  await page.getByTestId('pipe-next').click()
  await expect(page).toHaveURL(/\/train/)
})

test('a failed runs request reads as unavailable, never as "no runs yet"', async ({ page }) => {
  await page.route('**/api/runs/page*', (route) => route.fulfill({ status: 500, contentType: 'application/json', body: '{"detail":"boom"}' }))
  await page.goto(u('/arena'))
  await expect(chip(page, 'train')).toHaveAttribute('data-status', 'unknown')
  await expect(chip(page, 'train')).toHaveAttribute('aria-label', 'Train: status unavailable')
  await expect(page.getByTestId('pipe-next')).toHaveCount(0)
})

test('palette lists pipeline commands and navigates', async ({ page }) => {
  await page.goto(u('/arena'))
  await page.keyboard.press('Control+k')
  await page.getByRole('combobox').fill('pipeline')
  await expect(page.getByRole('option', { name: /Pipeline: Deploy \(no runs yet\)/ })).toBeVisible()
  await page.getByRole('option', { name: /Pipeline: Eval/ }).click()
  await expect(page).toHaveURL(/\/train\/tester/)
})
