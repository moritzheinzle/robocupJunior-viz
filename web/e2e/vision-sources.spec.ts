import { expect, test as base, type Page } from '@playwright/test'
import { api, configure, fake, info, startRobotServer, waitFor } from './robot-fixture.ts'
import type { RunningServer } from './server.ts'

// Vision camera sources (#81) against the fake CM5 on 127.0.0.1 (e2e/fake_robot_server.py). Nothing here reaches a real robot.
let server: RunningServer
base.beforeEach(async () => {
  server = await startRobotServer()
})
base.afterEach(async () => {
  await server?.stop()
})
const test = base

async function openVision(page: Page): Promise<void> {
  await page.goto(`${server.url}/vision`)
  await page.waitForURL(/\/vision\/\w+/)
  await expect(page.getByTestId('vision-canvas').locator('.react-flow__node').first()).toBeVisible({ timeout: 30_000 })
}

async function pick(page: Page, name: RegExp | string): Promise<void> {
  await page.getByRole('combobox', { name: 'Source' }).click()
  await page.getByRole('option', { name }).click()
}

test('selecting CM5 or external sources connects nothing and says what to do', async ({ page }) => {
  await configure(server.url)
  await openVision(page)
  await pick(page, /CM5 camera/)
  const note = page.getByTestId('vision-source-status')
  await expect(note).toContainText('not connected')
  await expect(note).toContainText('Connect it in Robot')
  await expect(page.getByTestId('vision-source-veil').first()).toContainText('No frame')
  await pick(page, /External dual/)
  await expect(note).toContainText('--live-api')
  await pick(page, /Sim dual/)
  await expect(page.getByTestId('vision-source-veil')).toHaveCount(0)
  await page.waitForTimeout(800)
  expect((await info(server.url)).cm5_counts).toEqual({})
  const s = (await api<{ vision: { polling: boolean }; calib: { polling: boolean } }>(server.url, 'GET', '/api/robot/status')).data
  expect(s.vision.polling || s.calib.polling).toBe(false)
})

test('a connected CM5 camera is live, then shows stale when its frames stop', async ({ page }) => {
  await configure(server.url)
  await api(server.url, 'POST', '/api/robot/link/connect', { endpoint: 'calib' })
  await openVision(page)
  await pick(page, /CM5 camera/)
  await expect(page.getByTestId('vision-source-veil')).toHaveCount(0, { timeout: 15_000 })
  await expect(page.getByTestId('vision-stats')).toContainText('ms')
  await expect.poll(async () => (await info(server.url)).cm5_counts['/frame.jpg'] ?? 0, { timeout: 15_000 }).toBeGreaterThan(0)
  await fake(server.url, 'frames', { status: 404 })
  await expect(page.getByTestId('vision-source-veil').first()).toContainText('Stale', { timeout: 15_000 })
  await expect(page.getByTestId('vision-source-status')).toContainText('No new frame')
  await fake(server.url, 'frames', { status: 200 })
  await waitFor(async () => (await page.getByTestId('vision-source-veil').count()) === 0, 15_000, 'live again')
})

test('the sim dual source shows both cameras side by side', async ({ page }) => {
  await openVision(page)
  await pick(page, /Sim dual/)
  await expect(page.getByText('Output (left | right)')).toBeVisible()
  await expect(page.getByTestId('vision-stats')).toContainText('ms')
})
