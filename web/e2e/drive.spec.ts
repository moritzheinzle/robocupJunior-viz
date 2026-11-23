import { expect, test, waitReady } from './fixtures.ts'
import type { Page } from '@playwright/test'

type Pose = { x: number; y: number; z: number; yaw_deg: number }
const pose = async (page: Page): Promise<Pose> => ((await (await page.request.get('/api/arena/state')).json()) as { pose: Pose }).pose
const moved = (a: Pose, b: Pose) => Math.hypot(a.x - b.x, a.z - b.z) + Math.abs(a.yaw_deg - b.yaw_deg) / 10

async function open(page: Page, path: string) {
  await page.goto(path)
  await page.request.post('/api/arena/robot/reset')
  await expect(page.getByTestId('drive-dock')).toBeVisible()
  await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur())
}

/** After the robot has been told to stop, the pose must settle. */
async function expectStopped(page: Page) {
  await page.waitForTimeout(600)
  const a = await pose(page)
  await page.waitForTimeout(700)
  expect(moved(a, await pose(page))).toBeLessThan(0.002)
}

for (const section of ['maze', 'vision']) {
  test(`drive mode steers from ${section} and stops on release`, async ({ page }) => {
    await open(page, `/${section}`)
    const dock = page.getByTestId('drive-dock')
    await expect(dock).toHaveAttribute('data-drive', 'off')
    const start = await pose(page)

    // off: W does nothing
    await page.keyboard.down('w')
    await page.waitForTimeout(500)
    await page.keyboard.up('w')
    expect(moved(start, await pose(page))).toBeLessThan(0.002)

    await page.keyboard.press('`')
    await expect(dock).toHaveAttribute('data-drive', 'on')
    await expect(page.getByTestId('drive-pose')).toContainText('yaw')
    await page.keyboard.down('w')
    await expect.poll(async () => moved(start, await pose(page)), { timeout: 8000 }).toBeGreaterThan(0.02)
    await page.keyboard.up('w')
    await expectStopped(page)

    // reload: drive mode does not persist
    await page.reload()
    await expect(page.getByTestId('drive-dock')).toHaveAttribute('data-drive', 'off')
  })
}

test('typing in a field does not drive', async ({ page }) => {
  await open(page, '/vision')
  await page.keyboard.press('`')
  await page.evaluate(() => {
    const i = document.createElement('input')
    i.id = 'e2e-field'
    document.body.append(i)
    i.focus()
  })
  const start = await pose(page)
  await page.keyboard.down('w')
  await page.waitForTimeout(700)
  await page.keyboard.up('w')
  await expect(page.locator('#e2e-field')).toHaveValue('w')
  expect(moved(start, await pose(page))).toBeLessThan(0.002)
})

test('an open dialog does not drive', async ({ page }) => {
  await open(page, '/maze')
  await page.keyboard.press('`')
  await page.keyboard.press('?')
  await expect(page.getByRole('dialog')).toBeVisible()
  const start = await pose(page)
  await page.keyboard.down('w')
  await page.waitForTimeout(700)
  await page.keyboard.up('w')
  expect(moved(start, await pose(page))).toBeLessThan(0.002)
  await page.keyboard.press('Escape')
})

test('window blur and switching drive mode off release a held key', async ({ page }) => {
  await open(page, '/data')
  await page.keyboard.press('`')
  const start = await pose(page)
  await page.keyboard.down('w')
  await expect.poll(async () => moved(start, await pose(page)), { timeout: 8000 }).toBeGreaterThan(0.02)
  await page.evaluate(() => window.dispatchEvent(new Event('blur')))
  await expectStopped(page)
  await page.keyboard.up('w')

  await page.keyboard.down('w')
  const mid = await pose(page)
  await expect.poll(async () => moved(mid, await pose(page)), { timeout: 8000 }).toBeGreaterThan(0.02)
  await page.keyboard.press('`')
  await expect(page.getByTestId('drive-dock')).toHaveAttribute('data-drive', 'off')
  await expectStopped(page)
  await page.keyboard.up('w')
})

test('the dock is hidden in the Arena and the stream only runs while expanded', async ({ page }) => {
  await page.goto('/arena')
  await waitReady(page)
  await expect(page.getByTestId('drive-dock')).toHaveCount(0)
  await page.goto('/runs')
  // collapsed by default: no stream subscription
  await expect(page.locator('[data-stream="arena.cam.left"]')).toHaveCount(0)
  await page.getByTestId('drive-collapse').click()
  await expect(page.locator('[data-stream="arena.cam.left"][data-ready="1"]')).toBeVisible({ timeout: 15_000 })
  await page.getByTestId('drive-collapse').click()
  await expect(page.locator('[data-stream="arena.cam.left"]')).toHaveCount(0)
})
