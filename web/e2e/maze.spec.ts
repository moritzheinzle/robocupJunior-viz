import type { Page } from '@playwright/test'
import { expect, test } from './fixtures.ts'

async function tilePoint(page: Page, col: number, row: number, fx = 0.5, fy = 0.5): Promise<[number, number]> {
  return page.evaluate(
    ([c, r, x, y]) => {
      const el = document.querySelector<HTMLElement>('[data-testid=maze-canvas]')!
      const b = el.getBoundingClientRect()
      return [b.left + Number(el.dataset.ox) + (c + x) * Number(el.dataset.scale), b.top + Number(el.dataset.oy) + (r + y) * Number(el.dataset.scale)] as [number, number]
    },
    [col, row, fx, fy],
  )
}
const click = async (page: Page, col: number, row: number, fx = 0.5, fy = 0.5) => {
  const [x, y] = await tilePoint(page, col, row, fx, fy)
  await page.mouse.click(x, y)
}

test('maze editor: draw, paint, undo, validate, apply, generate', async ({ page, request, baseURL }) => {
  await page.goto('/maze')
  await expect(page.getByTestId('maze-editor')).toHaveAttribute('data-ready', '1', { timeout: 20_000 })
  await expect(page.getByTestId('maze-canvas')).toHaveAttribute('data-scale', /.+/)
  await expect(page.getByTestId('maze-dirty')).toHaveCount(0)
  const rev0 = ((await (await request.get(`${baseURL}/api/maze`)).json()) as { maze_rev: number }).maze_rev

  // draw a wall on the top edge of tile (4,3) and paint tile (0,5) blue
  await page.keyboard.press('w')
  await expect(page.getByTestId('maze-status-tool')).toHaveText('Walls')
  await click(page, 4, 3, 0.5, 0.05)
  await page.keyboard.press('p')
  await page.getByTestId('surface-blue').click()
  await click(page, 0, 5)
  await expect(page.getByTestId('maze-dirty')).toBeVisible()
  await expect(page.getByTestId('maze-undo')).toBeEnabled()

  // undo twice returns to the clean state
  await page.keyboard.press('Control+z')
  await page.keyboard.press('Control+z')
  await expect(page.getByTestId('maze-dirty')).toHaveCount(0)
  await page.keyboard.press('Control+Shift+z')
  await expect(page.getByTestId('maze-dirty')).toBeVisible()

  // a black tile under a victim is a rule error: the issue appears and a click focuses it
  await click(page, 1, 0)
  await expect(page.getByTestId('issue-row').first()).toBeVisible({ timeout: 8000 })
  const scale0 = Number(await page.getByTestId('maze-canvas').getAttribute('data-scale'))
  await page.getByTestId('tool-paint').click()
  await page.getByTestId('surface-black').click()
  await click(page, 1, 0)
  await expect(page.getByTestId('issue-row').filter({ hasText: /black/i }).first()).toBeVisible({ timeout: 8000 })
  await page.getByTestId('issue-row').filter({ hasText: /black/i }).first().click()
  await expect.poll(async () => Number(await page.getByTestId('maze-canvas').getAttribute('data-scale'))).toBeGreaterThanOrEqual(scale0)
  await expect(page.getByTestId('maze-status-issues')).toContainText('error')

  // apply to 3D: the job runs, maze.changed clears the dirty flag and the revision increments
  await page.getByTestId('maze-apply').click()
  await expect(page.getByTestId('maze-dirty')).toHaveCount(0, { timeout: 30_000 })
  const rev1 = ((await (await request.get(`${baseURL}/api/maze`)).json()) as { maze_rev: number }).maze_rev
  expect(rev1).toBeGreaterThan(rev0)

  // generator preview shows a maze and its issue count
  await page.getByTestId('maze-generate').click()
  await page.getByTestId('gen-preview').click()
  await expect(page.getByTestId('gen-meta')).toContainText('errors', { timeout: 20_000 })
  await expect(page.getByTestId('mini-maze')).toBeVisible()
  await page.keyboard.press('Escape')

  // restore the sample maze for the other specs, by typing its path (the ImGui "Custom Path" import)
  await page.getByTestId('maze-open').click()
  await page.getByRole('textbox', { name: 'Maze file path' }).fill('assets/sample_maze.json')
  await page.getByTestId('maze-open-path').click()
  await page.getByRole('button', { name: 'Discard and continue' }).click()
  await expect(page.getByTestId('maze-status-dirty')).toHaveText('In sync', { timeout: 20_000 })
})
