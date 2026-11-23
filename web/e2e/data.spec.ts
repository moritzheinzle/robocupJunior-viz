import { rmSync } from 'node:fs'
import { join } from 'node:path'
import { expect, test } from './fixtures.ts'
import { repoRoot } from './server.ts'

const TINY = 'e2e_c4_tiny'
test.afterAll(() => rmSync(join(repoRoot, 'datasets', TINY), { recursive: true, force: true }))

interface SettingsShape {
  data: { studio: { pose: { yaw_max_deg: number } } }
}

test('studio: N captures a victim view and the overlay shows the label', async ({ page }) => {
  await page.goto('/data/studio')
  await expect(page.getByTestId('studio-stage')).toBeVisible()
  await page.keyboard.press('n')
  const canvas = page.locator('[data-stream="data.victim"]')
  await expect(canvas).toHaveAttribute('data-ready', '1', { timeout: 30_000 })
  const overlay = page.getByTestId('studio-overlay')
  await expect(overlay).toHaveAttribute('data-label', /.+/)
  await expect(page.getByTestId('studio-chips')).toContainText('seed')
  await expect(page.getByTestId('studio-history').getByRole('button')).toHaveCount(1)
  const seq1 = await page.getByTestId('studio-stage').getAttribute('data-seq')

  // a second capture adds to the filmstrip
  await page.getByTestId('studio-capture').click()
  await expect(page.getByTestId('studio-stage')).not.toHaveAttribute('data-seq', seq1!)
  await expect(page.getByTestId('studio-history').getByRole('button')).toHaveCount(2)
})

test('studio: a variance slider change persists', async ({ page, request, baseURL }) => {
  const yaw = async () => ((await (await request.get(`${baseURL}/api/settings`)).json()) as SettingsShape).data.studio.pose.yaw_max_deg
  await page.goto('/data/studio')
  const slider = page.getByRole('slider', { name: 'Yaw max' })
  const before = await yaw()
  await slider.focus()
  await slider.press('ArrowLeft')
  await expect.poll(yaw).toBeLessThan(before)
  const after = await yaw()
  await page.reload()
  await expect(page.getByRole('slider', { name: 'Yaw max' })).toHaveAttribute('aria-valuenow', String(after))
})

test('generate: a tiny Fast 2D dataset runs and shows its preview', async ({ page }) => {
  await page.goto('/data/generate')
  await expect(page.getByTestId('generate-tab')).toBeVisible()
  await page.getByRole('combobox', { name: 'Dataset' }).click()
  await page.getByRole('option', { name: 'New dataset…' }).click()
  const name = page.getByRole('textbox', { name: 'New dataset name' })
  await name.fill(TINY)
  await name.press('Enter')
  const samples = page.getByRole('textbox', { name: 'Samples' })
  await samples.fill('20')
  await samples.press('Enter')
  await expect(page.getByTestId('gen-output')).toHaveText(`datasets/${TINY}`)
  await expect(page.getByTestId('gen-estimate')).toContainText('20')

  await page.getByTestId('gen-start').click()
  await expect(page.getByTestId('gen-result')).toBeVisible({ timeout: 60_000 })
  const img = page.getByTestId('gen-preview')
  await expect(img).toBeVisible()
  await expect.poll(() => img.evaluate((i: HTMLImageElement) => i.complete && i.naturalWidth)).toBeGreaterThan(0)
  await expect(page.getByTestId('gen-counts')).toContainText('happy')
  await expect(page.getByRole('link', { name: /Open in Explore/ })).toHaveAttribute('href', `/data/explore?dataset=${TINY}`)
})
