import { expect, test } from './fixtures.ts'

test('the inspector shows live status and toggles with ]', async ({ arena: page }) => {
  const inspector = page.getByTestId('inspector')
  await expect(inspector).toBeVisible()
  await expect(inspector.getByText('ToF sensors')).toBeVisible()
  await expect(page.getByTestId('nav-state')).not.toHaveText('–')
  await page.keyboard.press(']')
  await expect(inspector).toHaveCount(0)
  await page.keyboard.press(']')
  await expect(inspector).toBeVisible()
})

test('dragging a slider changes the persisted setting', async ({ arena: page, request, baseURL }) => {
  const get = async () => ((await (await request.get(`${baseURL}/api/settings`)).json()) as { arena: { drive: { manual_speed: number } } }).arena.drive.manual_speed
  const thumb = page.getByRole('slider', { name: 'Manual', exact: true })
  await thumb.focus()
  await page.keyboard.press('End')
  await expect.poll(get, { timeout: 10_000 }).toBeCloseTo(0.4, 5) // max comes from the schema
  await page.keyboard.press('Home')
  await expect.poll(get, { timeout: 10_000 }).toBeCloseTo(0.05, 5)
  await request.patch(`${baseURL}/api/settings`, { data: { arena: { drive: { manual_speed: null } } } }) // back to the default
})

test('2D view renders the maze', async ({ arena: page }) => {
  await page.getByRole('radio', { name: '2D map' }).click()
  const map = page.getByTestId('map2d')
  await expect(map).toHaveAttribute('data-ready', '1', { timeout: 10_000 })
  const painted = await map.locator('canvas').evaluate((cv: HTMLCanvasElement) => {
    const d = cv.getContext('2d')!.getImageData(0, 0, cv.width, cv.height).data
    const first = [d[0], d[1], d[2]]
    for (let i = 0; i < d.length; i += 4 * 97) if (d[i] !== first[0] || d[i + 1] !== first[1] || d[i + 2] !== first[2]) return true
    return false
  })
  expect(painted).toBe(true)
  await page.getByRole('radio', { name: 'Split view' }).click()
  await expect(page.getByTestId('viewport')).toBeVisible()
  await expect(page.getByTestId('map2d')).toHaveAttribute('data-ready', '1')
})

test('lights tab: add and remove a light', async ({ arena: page }) => {
  await page.getByRole('tab', { name: 'Lights' }).click()
  await page.getByTestId('light-add').click()
  await expect(page.getByRole('combobox', { name: 'Select light' })).toBeVisible()
  await page.getByRole('combobox', { name: 'Select light' }).click()
  await expect(page.getByRole('option')).toHaveCount(2)
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'Remove selected light' }).click()
  await page.getByRole('combobox', { name: 'Select light' }).click()
  await expect(page.getByRole('option')).toHaveCount(1)
  await page.keyboard.press('Escape')
})
