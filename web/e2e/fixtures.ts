import { test as base, expect, type Page } from '@playwright/test'

export const test = base.extend<{ arena: Page }>({
  baseURL: async ({}, use) => {
    await use(process.env.RCJ_E2E_URL)
  },
  /** The Arena page with every stream drawn once. The robot is reset and idle. */
  arena: async ({ page }, use) => {
    await page.goto('/arena')
    await waitReady(page)
    await page.getByTestId('arena-reset').click()
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur())
    await use(page)
  },
})
export { expect }

/** Wait until every `<StreamCanvas>` on the page has drawn its first frame (`data-ready="1"`). */
export async function waitReady(page: Page, timeout = 30_000): Promise<void> {
  await page.waitForFunction(
    () => {
      const els = [...document.querySelectorAll<HTMLElement>('[data-stream]')]
      return els.length > 0 && els.every((e) => e.dataset.ready === '1')
    },
    undefined,
    { timeout },
  )
}

/** RGBA of the centre pixel of a stream's canvas, read straight from the backing store. */
export async function centrePixel(page: Page, streamKey: string): Promise<[number, number, number, number]> {
  return page.evaluate((key) => {
    const cv = document.querySelector<HTMLCanvasElement>(`[data-stream="${key}"] canvas`)!
    const d = cv.getContext('2d')!.getImageData(Math.floor(cv.width / 2), Math.floor(cv.height / 2), 1, 1).data
    return [d[0], d[1], d[2], d[3]] as [number, number, number, number]
  }, streamKey)
}
