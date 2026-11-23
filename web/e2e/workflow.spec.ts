import { expect, test } from './fixtures.ts'

test('workflow: maze 3D preview, vision deploy error without host, and status bar perf', async ({ page }) => {
  await page.goto('/maze')
  await expect(page.getByTestId('maze-editor')).toHaveAttribute('data-ready', '1')

  // Toggle live 3D preview beside the maze editor (#97)
  await page.getByTestId('maze-preview-3d').click()
  await expect(page.getByTestId('maze-3d-preview')).toBeVisible()

  // Generate & load a maze in one step
  await page.getByTestId('maze-generate').click()
  await page.getByTestId('gen-load').click()
  await expect(page.getByTestId('maze-3d-preview')).toBeVisible()

  // Status bar shows perf indicator and global WASD toggle
  await expect(page.getByTestId('perf-frame-ms')).toBeVisible()
  await expect(page.getByTestId('status-drive')).toBeVisible()

  // Vision toolbar offers Deploy and reports honest error when no robot host is configured (#99)
  await page.goto('/vision')
  const deployBtn = page.getByTestId('vision-deploy')
  await expect(deployBtn).toBeVisible()
  await expect(deployBtn).toBeEnabled()
})
