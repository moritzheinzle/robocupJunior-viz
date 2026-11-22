import { expect, test } from './fixtures.ts'

test('Space toggles auto-explore and the header button follows', async ({ arena: page }) => {
  const auto = page.getByTestId('arena-auto')
  await expect(auto).toContainText('Auto-explore')
  await page.keyboard.press('Space')
  await expect(auto).toContainText('Pause', { timeout: 10_000 })
  await auto.click()
  await expect(auto).toContainText('Auto-explore', { timeout: 10_000 })
})

test('C hides and shows the camera strip (unsubscribes the cams)', async ({ arena: page }) => {
  await expect(page.getByTestId('cam-strip')).toBeVisible()
  await page.keyboard.press('c')
  await expect(page.getByTestId('cam-strip')).toHaveCount(0)
  await page.keyboard.press('c')
  await expect(page.getByTestId('cam-strip')).toBeVisible()
  await expect(page.locator('[data-stream="arena.cam.left"][data-ready="1"]')).toBeVisible({ timeout: 10_000 })
})
