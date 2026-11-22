// Screenshot harness: npm run shots -- --url http://127.0.0.1:4173 --out <dir> [--paths /__ds,/arena] [--split]
// Without --url it serves the production build with `vite preview` (run `npm run build` first).
import { spawn } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { createServer } from 'node:net'
import { join } from 'node:path'
import { chromium } from '@playwright/test'

const args = process.argv.slice(2)
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`)
  return i >= 0 ? args[i + 1] : fallback
}
const out = opt('out', 'shots')
const paths = opt('paths', '/__ds').split(',')
const split = args.includes('--split')
const themes = opt('themes', 'light,dark').split(',')
mkdirSync(out, { recursive: true })

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = createServer()
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address()
      srv.close(() => resolve(port))
    })
    srv.on('error', reject)
  })
}

let url = opt('url')
let preview = null
if (!url) {
  const port = await freePort()
  preview = spawn('npx', ['vite', 'preview', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], {
    stdio: ['ignore', 'pipe', 'inherit'],
  })
  url = `http://127.0.0.1:${port}`
  for (let i = 0; i < 100; i++) {
    try {
      if ((await fetch(url)).ok) break
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 100))
  }
}

const browser = await chromium.launch()
try {
  for (const theme of themes) {
    const ctx = await browser.newContext({
      viewport: { width: 1600, height: 1000 },
      deviceScaleFactor: 2,
      colorScheme: theme,
    })
    await ctx.addInitScript((t) => localStorage.setItem('rcj.theme', t), theme)
    const page = await ctx.newPage()
    for (const p of paths) {
      const name = p.replace(/^\/+/, '').replace(/[^\w-]+/g, '_') || 'index'
      await page.goto(new URL(p, url).toString(), { waitUntil: 'networkidle' })
      await page.evaluate(() => document.fonts.ready)
      const file = join(out, `${name}-${theme}.png`)
      await page.screenshot({ path: file, fullPage: true })
      console.log(file)
      if (split) {
        for (const el of await page.locator('section[id]').all()) {
          const id = await el.getAttribute('id')
          const f = join(out, `${name}-${theme}-${id}.png`)
          await el.screenshot({ path: f })
          console.log(f)
        }
      }
    }
    await ctx.close()
  }
} finally {
  await browser.close()
  preview?.kill()
}
