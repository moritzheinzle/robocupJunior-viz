import { expect, test } from './fixtures.ts'

test('run a short evaluation from the drawer, read the results and load the replay @heavy', async ({ arena: page }) => {
  await page.keyboard.press('e')
  const drawer = page.getByTestId('eval-drawer')
  await expect(drawer).toBeVisible()

  // two pipelines, a short run
  await drawer.getByRole('button', { name: 'None', exact: true }).click()
  await drawer.getByRole('checkbox', { name: 'P1: Smiley Adaptive+Ellipse' }).check()
  await drawer.getByRole('checkbox', { name: 'P5: Canny+ConvexHull' }).check()
  const maxTime = drawer.getByRole('textbox', { name: 'Max time' })
  await maxTime.fill('6')
  await maxTime.press('Enter')

  await drawer.getByTestId('eval-run').click()
  const results = drawer.getByRole('grid', { name: 'Evaluation results' })
  await expect(results.getByRole('row')).toHaveCount(3, { timeout: 90_000 }) // header + 2 pipelines
  await expect(drawer.getByTestId('eval-run')).toBeVisible({ timeout: 30_000 }) // job finished, Stop is gone

  // the arena stays alive: its stream keeps drawing
  await expect(page.getByTestId('viewport')).toBeVisible()

  await results.getByRole('row').nth(1).click()
  const breakdown = drawer.getByTestId('eval-breakdown')
  await expect(breakdown).toBeVisible()
  await expect(breakdown.getByRole('grid', { name: 'Victim matches' }).getByRole('row').nth(1)).toBeVisible()

  await breakdown.getByTestId('eval-load-replay').click()
  await expect(page.getByTestId('replay-bar')).toBeVisible({ timeout: 10_000 })
})

test('the drawer toggles with E and from the header, and remembers it is open', async ({ arena: page }) => {
  const drawer = page.getByTestId('eval-drawer')
  await expect(drawer).toHaveCount(0)
  await page.getByTestId('eval-toggle').click()
  await expect(drawer).toBeVisible()
  await page.reload()
  await expect(page.getByTestId('eval-drawer')).toBeVisible()
  await page.keyboard.press('e')
  await expect(page.getByTestId('eval-drawer')).toHaveCount(0)
})
