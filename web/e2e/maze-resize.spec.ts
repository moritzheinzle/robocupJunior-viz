import type { Page } from '@playwright/test'
import { expect, test } from './fixtures.ts'

async function openEditor(page: Page) {
  await page.goto('/maze')
  await expect(page.getByTestId('maze-editor')).toHaveAttribute('data-ready', '1', { timeout: 20_000 })
  await expect(page.getByTestId('maze-canvas')).toHaveAttribute('data-scale', /.+/)
}
const grid = (page: Page) => page.getByTestId('maze-inspector').getByText(/^\d+ x \d+$/).first()
const size = async (page: Page) => (await grid(page).innerText()).trim()

async function restore(page: Page) {
  await page.getByTestId('maze-open').click()
  await page.getByRole('textbox', { name: 'Maze file path' }).fill('assets/sample_maze.json')
  await page.getByTestId('maze-open-path').click()
  const discard = page.getByRole('button', { name: 'Discard and continue' })
  if (await discard.isVisible().catch(() => false)) await discard.click()
  await expect(page.getByTestId('maze-status-dirty')).toHaveText('In sync', { timeout: 20_000 })
}

test('maze resize: lossless add, confirmed removal, one undo step', async ({ page }) => {
  await openEditor(page)
  const before = await size(page)
  const [c, r] = before.split(' x ').map(Number)

  // growing never asks and is one undo step
  await page.getByTestId('grid-add-E').click()
  await expect(grid(page)).toHaveText(`${c + 1} x ${r}`)
  await page.getByTestId('grid-add-S').click()
  await expect(grid(page)).toHaveText(`${c + 1} x ${r + 1}`)
  await page.keyboard.press('Control+z')
  await expect(grid(page)).toHaveText(`${c + 1} x ${r}`)
  await page.keyboard.press('Control+z')
  await expect(grid(page)).toHaveText(before)
  await expect(page.getByTestId('maze-dirty')).toHaveCount(0)

  // removing a row that holds walls asks first and names what is lost; cancel keeps everything
  await page.getByTestId('grid-remove-N').click()
  const dialog = page.getByRole('alertdialog').or(page.getByRole('dialog'))
  await expect(dialog).toContainText(/deletes .*(wall|victim|obstacle|special|ramp)/)
  await dialog.getByRole('button', { name: 'Cancel' }).click()
  await expect(grid(page)).toHaveText(before)

  // confirm removal, then undo restores the exact size and a clean state
  await page.getByTestId('grid-remove-N').click()
  await dialog.getByRole('button', { name: 'Remove' }).click()
  await expect(grid(page)).toHaveText(`${c} x ${r - 1}`)
  await expect(page.getByTestId('maze-dirty')).toBeVisible()
  await page.keyboard.press('Control+z')
  await expect(grid(page)).toHaveText(before)
  await expect(page.getByTestId('maze-dirty')).toHaveCount(0)

  // a freshly added (empty) line can be removed again without a prompt
  await page.getByTestId('grid-add-W').click()
  await page.getByTestId('grid-remove-W').click()
  await expect(dialog).toHaveCount(0)
  await expect(grid(page)).toHaveText(before)
})

test('maze stairs/ramps: place, edit, move, remove, undo', async ({ page }) => {
  await openEditor(page)
  await page.keyboard.press('r')
  const tilePt = async (col: number, row: number, fx: number, fy: number) =>
    page.evaluate(
      ([c, r, x, y]) => {
        const el = document.querySelector<HTMLElement>('[data-testid=maze-canvas]')!
        const b = el.getBoundingClientRect()
        return [b.left + Number(el.dataset.ox) + (c + x) * Number(el.dataset.scale), b.top + Number(el.dataset.oy) + (r + y) * Number(el.dataset.scale)] as [number, number]
      },
      [col, row, fx, fy],
    )
  const [x, y] = await tilePt(2, 2, 0.9, 0.5)
  await page.mouse.click(x, y)
  await expect(page.getByTestId('maze-dirty')).toBeVisible()

  await page.keyboard.press('v')
  const [sx, sy] = await tilePt(2, 2, 0.5, 0.5)
  await page.mouse.click(sx, sy)
  await expect(page.getByTestId('ramp-incline')).toBeVisible()

  // end height drives the incline and a too steep ramp is flagged
  await page.getByRole('textbox', { name: 'Ramp end height' }).fill('600')
  await page.getByRole('textbox', { name: 'Ramp end height' }).press('Enter')
  await expect(page.getByTestId('ramp-incline')).toContainText('max 25')

  // move it one tile and remove it
  await page.getByTestId('ramp-move-S').click()
  await expect(page.getByText('Tile 2,3')).toBeVisible()
  await page.getByTestId('ramp-remove').click()
  await expect(page.getByTestId('ramp-incline')).toHaveCount(0)

  // everything is undoable back to clean
  for (let i = 0; i < 5; i++) await page.keyboard.press('Control+z')
  await expect(page.getByTestId('maze-dirty')).toHaveCount(0)
})

test('maze auto-apply: off by default, debounced, opt-in persists', async ({ page }) => {
  await openEditor(page)
  const sw = page.getByRole('switch', { name: 'Auto-apply to 3D' })
  await expect(sw).toHaveAttribute('aria-checked', 'false')

  // a blank maze is rule-clean, so auto-apply may act on it (the sample maze has rule errors, which it must not apply)
  await page.getByTestId('maze-open').click()
  await page.getByRole('button', { name: 'New blank maze' }).click()
  const discard = page.getByRole('button', { name: 'Discard and continue' })
  if (await discard.isVisible().catch(() => false)) await discard.click()
  await expect(page.getByTestId('maze-dirty')).toBeVisible()
  await expect(page.getByTestId('maze-status-issues')).toHaveText('0 errors · 0 warnings', { timeout: 10_000 })

  // off: an edit stays unapplied
  await page.getByTestId('grid-add-E').click()
  await expect(page.getByTestId('maze-dirty')).toBeVisible()
  await page.waitForTimeout(3000)
  await expect(page.getByTestId('maze-dirty')).toBeVisible()

  // on: not applied right away, applied after the debounce; a further edit restarts it
  await sw.click()
  await expect(sw).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('maze-dirty')).toHaveCount(0, { timeout: 30_000 }) // quiet for >1.5 s already: applied
  await page.getByTestId('grid-add-S').click()
  await expect(page.getByTestId('maze-dirty')).toBeVisible()
  await page.waitForTimeout(600)
  await expect(page.getByTestId('maze-dirty')).toBeVisible() // still inside the debounce window
  await expect(page.getByTestId('maze-dirty')).toHaveCount(0, { timeout: 30_000 })

  // persisted across a reload, then switch off again for the other specs
  await page.reload()
  await expect(page.getByTestId('maze-editor')).toHaveAttribute('data-ready', '1', { timeout: 20_000 })
  const sw2 = page.getByRole('switch', { name: 'Auto-apply to 3D' })
  await expect(sw2).toHaveAttribute('aria-checked', 'true')
  await sw2.click()
  await expect(sw2).toHaveAttribute('aria-checked', 'false')
  await restore(page)
})
