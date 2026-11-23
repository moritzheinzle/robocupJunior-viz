// Screenshot harness: npm run shots -- --section arena[,__ds] [--out DIR] [--themes light,dark] [--url URL]
// Writes <section>[-<action>]-<theme>@2x.png (1600x1000 at DPR 2).
// A section may carry an action suffix: arena+auto (auto-explore running), arena+tray (jobs tray open), arena+palette (Ctrl+K),
// train/tester: train/train+trun, +tdone, train/tester+tpred, +teval (see trainAction). arena+help (?), arena+eval (eval drawer with results), arena+nocams (camera strip hidden). `--paths /arena,/__ds+x` takes raw URL paths instead.
// Without --url it starts `rcj-sim --no-browser --port 0` on the sample maze (needs `npm run build` first); `__ds`-only runs use `vite preview`.
import { spawn } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { chromium } from '@playwright/test'
import { repoRoot, startServer } from './server.ts'
import { buildBenchmark, endEvolutions, startEvolution, waitDetail } from './evolve-fixture.ts'
import { IDS, seedRuns } from './runs-fixture.ts'
import { api as robotApi, configure as robotConfigure, fake as robotFake, info as robotInfo, seedRobot } from './robot-fixture.ts'
import { cleanup as cleanupTrain, ensureDataset, startTinyTraining, trainToCompletion, waitJob } from './train-fixture.ts'

const args = process.argv.slice(2)
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`)
  return i >= 0 ? args[i + 1] : fallback
}
const out = opt('out', join(tmpdir(), 'rcj-shots'))
const specs = opt('paths')?.split(',') ?? opt('section', '__ds').split(',').map((s) => (s.startsWith('/') ? s : `/${s}`))
const split = args.includes('--split')
const themes = opt('themes', 'light,dark').split(',')
const [vw, vh] = opt('viewport', '1600x1000').split('x').map(Number)
const suffix = opt('suffix', '')
mkdirSync(out, { recursive: true })

const freePort = () =>
  new Promise((resolve, reject) => {
    const srv = createServer()
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address()
      srv.close(() => resolve(port))
    })
    srv.on('error', reject)
  })

let url = opt('url')
let stop = async () => {}
if (!url) {
  if (specs.every((s) => s.startsWith('/__ds'))) {
    const port = await freePort()
    const preview = spawn('npx', ['vite', 'preview', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], { stdio: ['ignore', 'pipe', 'inherit'] })
    stop = async () => void preview.kill()
    url = `http://127.0.0.1:${port}`
    for (let i = 0; i < 100; i++) {
      try {
        if ((await fetch(url)).ok) break
      } catch {
        /* not up yet */
      }
      await new Promise((r) => setTimeout(r, 100))
    }
  } else {
    // /robot* shots run against the fake CM5 server (e2e/fake_robot_server.py): localhost only, fake ssh/scp, no real robot
    const robot = specs.some((s) => s.startsWith('/robot'))
    if (robot && !specs.every((s) => s.startsWith('/robot'))) throw new Error('shoot /robot* separately from other sections')
    const server = await startServer({ fakeRobot: robot, seed: robot ? seedRobot : specs.some((s) => s.startsWith('/runs')) ? seedRuns : undefined })
    stop = server.stop
    url = server.url
  }
}

// Maze editor actions: `tile` selects a tile, `issues` makes a rule violation and clicks it, `gen` opens the generator with a preview,
// `open` opens the maze list, `victim` picks the cognitive victim tool, `paint` the paint tool, `floor` adds a floor.
async function mazeAction(page, a) {
  const tilePoint = (col, row, fx = 0.5, fy = 0.5) =>
    page.evaluate(([c, r, x, y]) => {
      const el = document.querySelector('[data-testid=maze-canvas]')
      const b = el.getBoundingClientRect()
      return [b.left + Number(el.dataset.ox) + (c + x) * Number(el.dataset.scale), b.top + Number(el.dataset.oy) + (r + y) * Number(el.dataset.scale)]
    }, [col, row, fx, fy])
  const click = async (col, row, fx, fy) => {
    const [x, y] = await tilePoint(col, row, fx, fy)
    await page.mouse.click(x, y)
  }
  if (a === 'tile') {
    await click(2, 2)
    await page.mouse.move(...(await tilePoint(3, 1)))
  } else if (a === 'issues') {
    await page.keyboard.press('p')
    await page.click('[data-testid=surface-black]')
    await click(1, 0)
    await page.waitForSelector('[data-testid=issue-row]', { timeout: 8000 })
    await page.keyboard.press('v')
    await page.click('[data-testid=issue-row]')
  } else if (a === 'gen') {
    await page.click('[data-testid=maze-generate]')
    await page.click('[data-testid=gen-preview]')
    await page.waitForSelector('[data-testid=gen-meta] .tnum', { timeout: 15000 })
  } else if (a === 'open') {
    await page.click('[data-testid=maze-open]')
    await page.waitForSelector('[data-testid=maze-item]')
  } else if (a === 'victim') {
    await page.keyboard.press('i')
    await page.getByRole('radio', { name: 'Cognitive victim' }).click()
    await page.mouse.move(...(await tilePoint(1, 0, 0.7, 0.08)))
  } else if (a === 'paint') {
    await page.keyboard.press('p')
    await page.click('[data-testid=surface-blue]')
    await page.mouse.move(...(await tilePoint(2, 1)))
  } else if (a === 'floor') {
    await page.click('[data-testid=level-add]')
  }
  await page.waitForTimeout(500)
}

// Train/Tester actions (they build `e2e_d3_ds` and `models/e2e_d3_tiny.onnx`, removed afterwards): `trun` shows a training run in flight
// (mid-way, then cancels), `tdone` a finished one, `tpred` the tester with a sample and perturbation, `teval` a finished batch evaluation.
let trainUsed = false
async function trainAction(page, a, baseUrl) {
  trainUsed = true
  if (a === 'trun') {
    const job = await startTinyTraining(baseUrl, 60)
    await page.reload({ waitUntil: 'networkidle' })
    await page.waitForFunction(() => document.querySelectorAll('[data-testid=chart-loss]')[0]?.dataset.points >= 3, undefined, { timeout: 120000 })
    await page.waitForTimeout(500)
    shotsCleanup.push(async () => { await fetch(`${baseUrl}/api/jobs/${job.id}/cancel`, { method: 'POST' }); await waitJob(baseUrl, job.id).catch(() => {}) })
  } else if (a === 'tdone') {
    await trainToCompletion(baseUrl, 8)
    await page.reload({ waitUntil: 'networkidle' })
    await page.getByTestId('train-results').waitFor({ timeout: 30000 })
    await page.getByTestId('confusion').waitFor()
  } else if (a === 'tpred') {
    await ensureDataset(baseUrl)
    await page.getByTestId('sample-grid').getByRole('option').nth(7).waitFor({ timeout: 15000 })
    await page.getByTestId('sample-grid').getByRole('option').nth(7).click()
    const noise = page.getByRole('slider', { name: 'Noise', exact: true })
    await noise.focus()
    for (let i = 0; i < 12; i++) await noise.press('ArrowRight')
    const rot = page.getByRole('slider', { name: 'Rotation', exact: true })
    await rot.focus()
    for (let i = 0; i < 15; i++) await rot.press('ArrowRight')
    await page.getByTestId('predict-result').locator('[data-testid=pred-label]').waitFor({ timeout: 15000 })
    await page.waitForTimeout(600)
  } else if (a === 'teval') {
    await ensureDataset(baseUrl)
    await page.getByRole('combobox', { name: 'Evaluation dataset' }).waitFor()
    await page.getByTestId('eval-start').click()
    await page.getByTestId('eval-results').waitFor({ timeout: 60000 })
    await page.waitForTimeout(800)
  }
}
const shotsCleanup = []

// Evolve actions (vision+eview etc.; the benchmark and evolutions live in memory of the shots server): `eview` the empty tool,
// `ebuilt` after building a benchmark in the UI, `erun` a running evolution, `epause` paused, `epartial` hard-cancelled mid-generation,
// `ereplace` the replace dialog, `ematrix` the palette with the Evolve commands.
let evolveUsed = false
async function evolveAction(page, a, baseUrl) {
  evolveUsed = true
  const open = async () => {
    if (!(await page.getByTestId('evolve').isVisible())) await page.getByRole('radio', { name: /Evolve/ }).click()
    await page.getByTestId('evolve').waitFor()
  }
  const running = async (pop = 20) => {
    await endEvolutions(baseUrl)
    const bench = await buildBenchmark(baseUrl)
    const job = await startEvolution(baseUrl, bench, 500, pop)
    await waitDetail(baseUrl, job, (d) => d.generation >= 4, 120000)
    await page.reload({ waitUntil: 'networkidle' })
    await open()
    await page.waitForFunction(() => Number(document.querySelector('[data-testid=evolve-chart-fitness]')?.dataset.points) >= 4, undefined, { timeout: 30000 })
    await page.getByTestId('evolve-preview').locator('[data-stream][data-ready="1"]').waitFor({ timeout: 30000 })
    return job
  }
  if (a === 'eview') await open()
  else if (a === 'ebuilt') {
    await open()
    const f = page.getByRole('textbox', { name: 'Samples', exact: true })
    await f.fill('120')
    await f.press('Enter')
    await page.getByTestId('evolve-build').click()
    await page.getByTestId('evolve-packs').locator('[data-selected]').waitFor({ timeout: 60000 })
  } else if (a === 'erun') await running()
  else if (a === 'epause') {
    await running()
    await page.getByTestId('evolve-pause').click()
    await page.waitForFunction(() => document.querySelector('[data-testid=evolve-status]')?.dataset.state === 'paused', undefined, { timeout: 30000 })
  } else if (a === 'epartial') {
    await endEvolutions(baseUrl)
    const bench = await buildBenchmark(baseUrl)
    const job = await startEvolution(baseUrl, bench, 500, 40)
    await waitDetail(baseUrl, job, (d) => d.generation >= 3 && d.gen_done >= 8, 120000)
    await fetch(`${baseUrl}/api/jobs/${job}/cancel`, { method: 'POST' })
    await waitDetail(baseUrl, job, (d) => d.state === 'cancelled', 30000)
    await page.reload({ waitUntil: 'networkidle' })
    await open()
    await page.getByTestId('evolve-partial').waitFor({ timeout: 20000 })
    await page.getByTestId('evolve-preview').locator('[data-stream][data-ready="1"]').waitFor({ timeout: 30000 })
  } else if (a === 'ereplace') {
    await running()
    await page.getByTestId('evolve-to-replace').click()
    await page.getByTestId('evolve-replace-tabs').waitFor()
  } else if (a === 'esel') {
    await running()
    await page.getByRole('radio', { name: /^Population/ }).click()
    await page.getByTestId('evolve-candidates').getByRole('row').nth(4).click()
    await page.mouse.move(700, 700)
  }
}

// Data actions: `dcap` captures a victim view, `drun` starts a long Fast 2D generation and waits for its progress bar,
// `ddone` runs a short one to completion (its dataset is `shots_demo`, under the gitignored datasets/).
async function dataAction(page, a) {
  if (a === 'dcap') {
    await page.keyboard.press('n')
    await page.waitForSelector('[data-testid=studio-overlay]', { timeout: 30000 })
    await page.keyboard.press('n')
    await page.waitForFunction(() => document.querySelectorAll('[data-testid=studio-history] button').length >= 2, undefined, { timeout: 30000 })
  } else if (a === 'drun' || a === 'ddone') {
    await page.getByRole('combobox', { name: 'Dataset' }).click()
    await page.getByRole('option', { name: 'New dataset…' }).click()
    const name = page.getByRole('textbox', { name: 'New dataset name' })
    await name.fill('shots_demo')
    await name.press('Enter')
    const samples = page.getByRole('textbox', { name: 'Samples' })
    await samples.fill(a === 'drun' ? '100000' : '300')
    await samples.press('Enter')
    await page.waitForTimeout(300)
    await page.getByTestId('gen-start').click()
    if (a === 'drun') await page.getByTestId('gen-progress').waitFor({ timeout: 15000 })
    else await page.getByTestId('gen-result').waitFor({ timeout: 60000 })
    await page.waitForTimeout(1200)
  }
}

// Runs actions (the server is seeded with e2e/runs-fixture.ts): `rsel` ticks four runs, `rsearch` types a search, `rnone` an empty result,
// `rpal` the palette, `rcmp`/`rcmpall`/`rmix` open compare (four trainings / with all settings / mixed kinds and a downsampled series),
// `rpreview` opens JSON and image previews, `redit` provokes a 422, `rdel`/`rdeps` the delete dialogs, `rrun` a training in flight
// (cancelled afterwards), `rfresh` scrolls the list and starts a new run, `rgone` deletes the open run elsewhere.
const runsAct = async (page, a, baseUrl) => {
  const to = (path) => page.goto(new URL(path, baseUrl).toString(), { waitUntil: 'networkidle' })
  if (a === 'rsel') for (let i = 0; i < 4; i++) await page.getByRole('checkbox').nth(i).check()
  else if (a === 'rsearch') {
    await page.keyboard.press('/')
    await page.keyboard.type('lr 0.0')
    await page.waitForTimeout(700)
  } else if (a === 'rnone') {
    await page.keyboard.press('/')
    await page.keyboard.type('zzz-nothing')
    await page.waitForTimeout(700)
  } else if (a === 'rpal') {
    await page.keyboard.press('Control+k')
    await page.keyboard.type('runs')
  } else if (a === 'rcmp' || a === 'rcmpall') await to(`/runs/compare?ids=${IDS.a},${IDS.b},${IDS.c},${IDS.d}${a === 'rcmpall' ? '&diff=all' : ''}`)
  else if (a === 'rmix') await to(`/runs/compare?ids=${IDS.evolve},${IDS.long},${IDS.a}`)
  else if (a === 'rpreview') {
    await page.getByRole('button', { name: 'Preview confusion.json' }).click()
    await page.getByRole('button', { name: 'Preview report.txt' }).click()
    await page.getByRole('button', { name: 'Preview preview.png' }).click()
    await page.getByTestId('artifact-image').waitFor()
  } else if (a === 'redit') {
    await page.getByRole('textbox', { name: 'Add tag' }).fill('x'.repeat(41))
    await page.getByRole('textbox', { name: 'Add tag' }).press('Enter')
    await page.getByTestId('run-save').click()
    await page.getByTestId('run-edit-error').waitFor()
  } else if (a === 'rdel' || a === 'rdeps') {
    await page.getByTestId('run-delete').click()
    if (a === 'rdeps') {
      await page.getByTestId('run-delete-confirm').click()
      await page.getByTestId('run-dependents').waitFor()
    }
  } else if (a === 'rrun') {
    const job = await startTinyTraining(baseUrl, 80)
    shotsCleanup.push(async () => { await fetch(`${baseUrl}/api/jobs/${job.id}/cancel`, { method: 'POST' }); await waitJob(baseUrl, job.id).catch(() => {}) })
    trainUsed = true
    await to('/runs')
    await page.getByTestId('run-row').first().click()
    await page.waitForFunction(() => Number(document.querySelector('[data-testid=chart-loss]')?.dataset.points) >= 3, undefined, { timeout: 120000 })
  } else if (a === 'rfresh') {
    await page.locator('#runs-list').evaluate((el) => (el.scrollTop = 400))
    await fetch(`${baseUrl}/api/settings`, { method: 'PATCH', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ data: { generate: { mode: 'fast2d', out_dir: 'datasets/shots_runs_live', samples: 40, size: 32, append: false } } }) })
    const job = await (await fetch(`${baseUrl}/api/data/generate`, { method: 'POST' })).json()
    await waitJob(baseUrl, job.id)
    await page.getByTestId('runs-fresh').waitFor()
  } else if (a === 'rgone') {
    await fetch(`${baseUrl}/api/runs/${IDS.failed}`, { method: 'DELETE' })
    await page.getByTestId('run-gone').waitFor()
  }
  await page.waitForTimeout(600)
}

// Robot actions (fake CM5 + fake ssh/scp, localhost only): `botsetup` fresh install, `botlive` connected with stream and telemetry,
// `botfail` unreachable robot, `botstale` updates stopped, `botpower` the reboot confirm dialog, `botexp` an expired confirmation,
// `botdeploy`/`botdfail`/`botdrun` a finished / failed / running deploy, `botcal` the calibration tab with captures, `botres` a calibration result with the apply dialog,
// `botapplied` after applying it.
const botEnd = async (b, ep) => { await robotApi(b, 'POST', '/api/robot/link/disconnect', { endpoint: ep }) }
async function robotAction(page, a, baseUrl) {
  const connect = async (ep) => { await robotApi(baseUrl, 'POST', '/api/robot/link/connect', { endpoint: ep }) }
  const reload = async () => { await page.reload({ waitUntil: 'networkidle' }); await page.evaluate(() => document.fonts.ready) }
  const settle = (sel) => page.waitForSelector(sel, { timeout: 30000 })
  // leave nothing of the previous shot behind: updates on, no blocked or running deploy holding the SSH lock
  await robotFake(baseUrl, 'freeze', { on: false })
  await robotFake(baseUrl, 'ssh', { block_match: '', release: true })
  for (const j of (await robotApi(baseUrl, 'GET', '/api/jobs')).data ?? []) if (j.state === 'running' || j.state === 'queued') await robotApi(baseUrl, 'POST', `/api/jobs/${j.id}/cancel`)
  for (let i = 0; i < 100 && ((await robotApi(baseUrl, 'GET', '/api/jobs')).data ?? []).some((j) => j.state === 'running' || j.state === 'queued'); i++) await new Promise((r) => setTimeout(r, 100))
  if (a === 'botsetup') {
    await botEnd(baseUrl, 'vision'); await botEnd(baseUrl, 'calib')
    await robotApi(baseUrl, 'PATCH', '/api/settings', { robot: { connection: { host: '' } } })
    await reload()
  } else if (a === 'botlive') {
    await robotConfigure(baseUrl); await connect('vision'); await connect('calib')
    await robotFake(baseUrl, 'ssh', { running: true })
    await reload()
    await page.getByTestId('streamer-refresh').click()
    await settle('[data-testid=vision-stage][data-frame=live]')
    await page.waitForTimeout(800)
  } else if (a === 'botfail') {
    await botEnd(baseUrl, 'vision'); await botEnd(baseUrl, 'calib')
    await robotConfigure(baseUrl, { vision_port: (await robotInfo(baseUrl)).closed_port })
    await connect('vision')
    await reload()
    await settle('[data-testid=link-vision-state][data-state=failed]')
  } else if (a === 'botstale') {
    await robotConfigure(baseUrl); await connect('vision')
    await reload()
    await settle('[data-testid=tele-vision]')
    await robotFake(baseUrl, 'freeze', { on: true })
    await settle('[data-testid=link-vision-state][data-state=stale]')
  } else if (a === 'botpower' || a === 'botexp') {
    await robotConfigure(baseUrl)
    await reload()
    await page.getByTestId('power-reboot').click()
    await settle('[data-testid=power-dialog][data-phase=ready]')
    if (a === 'botexp') {
      await robotFake(baseUrl, 'clock', { advance_s: 40 })
      await page.getByTestId('power-confirm').click()
      await settle('[data-testid=power-dialog][data-phase=expired]')
    }
  } else if (a === 'botdeploy' || a === 'botdfail' || a === 'botdrun') {
    await robotConfigure(baseUrl)
    await robotFake(baseUrl, 'ssh', { fail_match: a === 'botdfail' ? 'g++' : '', block_match: a === 'botdrun' ? 'g++' : '', delay: 0 })
    await reload()
    await page.getByRole('switch', { name: 'Vision pipeline' }).click()
    await page.getByRole('switch', { name: 'Calibration server' }).click()
    await page.getByTestId('deploy-start').click()
    const want = a === 'botdeploy' ? 'succeeded' : a === 'botdfail' ? 'failed' : 'running'
    await settle(`[data-testid=deploy-job][data-state=${want}]`)
    if (a === 'botdrun') await page.waitForFunction(() => document.querySelector('[data-testid=deploy-steps] [data-status=running]')?.textContent?.match(/compile|build/i), undefined, { timeout: 30000 }).catch(() => {})
    await page.waitForTimeout(800)
    if (a === 'botdrun') shotsCleanup.push(async () => { await robotFake(baseUrl, 'ssh', { block_match: '', release: true }) })
  } else if (a === 'botcal' || a === 'botres' || a === 'botapplied') {
    await robotConfigure(baseUrl); await connect('calib')
    await reload()
    await settle('[data-stream="robot.calib"][data-ready="1"]')
    const count = async () => (await robotApi(baseUrl, 'GET', '/api/robot/calib/status')).data.count
    for (let i = (await count()); i < 8; i++) {
      await robotFake(baseUrl, 'view', { i })
      await page.waitForTimeout(350)
      await page.getByTestId('calib-capture-btn').click()
      await page.waitForFunction((n) => document.querySelector('[data-testid=calib-count]')?.dataset.count === String(n), i + 1, { timeout: 15000 })
    }
    await robotFake(baseUrl, 'view', { i: 3 })
    if (a !== 'botcal') {
      await page.getByTestId('calib-run-btn').click()
      await settle('[data-testid=calib-result]')
      await page.getByTestId('calib-apply').click()
      await settle('[data-testid=apply-dialog] table')
    }
    if (a === 'botapplied') {
      await page.getByTestId('apply-confirm').click()
      await settle('[data-testid=calib-applied]')
    }
    await page.waitForTimeout(500)
  }
  await page.waitForTimeout(500)
}

const browser = await chromium.launch()
try {
  for (const theme of themes) {
    const ctx = await browser.newContext({ viewport: { width: vw, height: vh }, deviceScaleFactor: 2, colorScheme: theme })
    await ctx.addInitScript((t) => { localStorage.setItem('rcj.theme', t); localStorage.removeItem('rcj.arena.ui'); localStorage.removeItem('rcj.maze.ui'); localStorage.removeItem('rcj.arena.eval'); localStorage.removeItem('rcj.arena.evalOpen'); localStorage.removeItem('rcj.split.arena.eval') }, theme)
    const page = await ctx.newPage()
    for (const spec of specs) {
      const [p, action] = spec.split('+')
      const name = (p.replace(/^\/+/, '').replace(/[^\w-]+/g, '_') || 'index') + (action ? `-${action}` : '') + suffix
      await page.goto(new URL(p, url).toString(), { waitUntil: 'networkidle' })
      await page.evaluate(() => document.fonts.ready)
      if (p.startsWith('/maze')) await page.waitForSelector('[data-testid=maze-editor][data-ready="1"] [data-testid=maze-canvas][data-scale]', { timeout: 15000 })
      if (!p.startsWith('/__ds')) {
        await page.waitForSelector('[data-testid=conn-status]:has-text("Connected")', { timeout: 5000 }).catch(() => {})
        // every StreamCanvas has drawn its first frame
        await page
          .waitForFunction(() => [...document.querySelectorAll('[data-stream]')].every((e) => e.dataset.ready === '1'), undefined, { timeout: 30000 })
          .catch(() => console.warn(`warning: ${p} streams not ready`))
      }
      const acts = (action ?? '').split('_').filter(Boolean)
      for (const a of acts) {
        if (a === 'tray') await page.click('[data-testid=jobs-trigger]')
        else if (a === 'palette') await page.keyboard.press('Control+k')
        else if (a === 'help') await page.keyboard.press('?')
        else if (a === 'nocams') await page.click('[aria-label="Fisheye cameras"]')
        else if (a === '2d') await page.getByRole('radio', { name: '2D map' }).click()
        else if (a === 'split') await page.getByRole('radio', { name: 'Split view' }).click()
        else if (a === 'lights' || a === 'scene' || a === 'lens') await page.getByRole('tab', { name: a[0].toUpperCase() + a.slice(1) }).click()
        else if (a === 'eval') {
          // open the eval drawer, run a short 3-pipeline evaluation and select the first result with its first victim
          await page.keyboard.press('e')
          const d = page.getByTestId('eval-drawer')
          await d.getByRole('button', { name: 'None', exact: true }).click()
          for (const n of ['P1: Smiley Adaptive+Ellipse', 'P5: Canny+ConvexHull', 'P8: Cog Ray-Sampler (12 rays)']) await d.getByRole('checkbox', { name: n }).check()
          const mt = d.getByRole('textbox', { name: 'Max time' })
          await mt.fill('120')
          await mt.press('Enter')
          await d.getByTestId('eval-run').click()
          await d.getByTestId('eval-stop').waitFor({ timeout: 20000 })
          await d.getByTestId('eval-run').waitFor({ timeout: 120000 })
          await d.getByRole('grid', { name: 'Evaluation results' }).getByRole('row').nth(3).waitFor({ timeout: 20000 })
          await d.getByRole('grid', { name: 'Evaluation results' }).getByRole('row').nth(1).click()
          const vm = d.getByRole('grid', { name: 'Victim matches' }).getByRole('row').filter({ hasText: 'Match' })
          await (await vm.count() ? vm.first() : d.getByRole('grid', { name: 'Victim matches' }).getByRole('row').nth(1)).click()
          await page.waitForTimeout(800)
        } else if (a === 'evalmap' || a === 'evallive') {
          // evalmap: a finished 2-pipeline run with the first result selected and the Map tab; evallive: mid-run live map
          await page.keyboard.press('e')
          const d = page.getByTestId('eval-drawer')
          await d.getByRole('button', { name: 'None', exact: true }).click()
          for (const n of ['P1: Smiley Adaptive+Ellipse', 'P8: Cog Ray-Sampler (12 rays)']) await d.getByRole('checkbox', { name: n }).check()
          const mt = d.getByRole('textbox', { name: 'Max time' })
          await mt.fill(a === 'evallive' ? '240' : '60')
          await mt.press('Enter')
          await d.getByTestId('eval-run').click()
          await d.getByTestId('eval-stop').waitFor({ timeout: 20000 })
          if (a === 'evallive') {
            await d.locator('[data-testid="eval-map"][data-final="0"]').waitFor({ timeout: 30000 })
            await page.waitForTimeout(7000)
          } else {
            await d.getByTestId('eval-run').waitFor({ timeout: 120000 })
            await d.getByRole('grid', { name: 'Evaluation results' }).getByRole('row').nth(2).waitFor({ timeout: 20000 })
            await d.getByRole('grid', { name: 'Evaluation results' }).getByRole('row').nth(1).click()
            await d.getByRole('radio', { name: 'Map' }).click()
            await d.locator('rect[data-visited="1"]').first().click()
          }
          await page.waitForTimeout(800)
        } else if (['tile', 'issues', 'gen', 'open', 'victim', 'paint', 'floor'].includes(a)) {
          await mazeAction(page, a)
        } else if (['trun', 'tdone', 'tpred', 'teval'].includes(a)) {
          await trainAction(page, a, url)
        } else if (['eview', 'ebuilt', 'erun', 'epause', 'epartial', 'ereplace', 'esel'].includes(a)) {
          await evolveAction(page, a, url)
        } else if (a.startsWith('r') && /^r(sel|search|none|pal|cmp|cmpall|mix|preview|edit|del|deps|run|fresh|gone)$/.test(a)) {
          await runsAct(page, a, url)
        } else if (a.startsWith('bot')) {
          await robotAction(page, a, url)
        } else if (['dcap', 'drun', 'ddone'].includes(a)) {
          await dataAction(page, a)
        } else if (['vsel', 'vadd', 'vpresets', 'vsrc', 'vboth'].includes(a)) {
          // Vision: vsel selects the ellipse filter node (inspector with legacy keys), vadd opens the node picker,
          // vpresets the presets dialog, vsrc the source list (unavailable sources disabled), vboth shows source and output
          if (a === 'vsel') await page.locator('[data-op=ellipse_filter]').first().click({ position: { x: 40, y: 12 } })
          else if (a === 'vadd') await page.getByTestId('vision-add').click()
          else if (a === 'vpresets') await page.getByTestId('vision-presets').click()
          else if (a === 'vsrc') await page.getByRole('combobox', { name: 'Source' }).click()
          else await page.getByRole('radio', { name: 'Both' }).click()
          await page.waitForTimeout(500)
        } else if (a === 'auto') {
          await page.click('[data-testid=arena-reset]')
          await page.click('[data-testid=arena-auto]')
          await page.waitForTimeout(6000)
        }
      }
      await page.waitForTimeout(action ? 700 : 250)
      const file = join(out, `${name}-${theme}@2x.png`)
      await page.screenshot({ path: file, fullPage: true })
      console.log(file)
      if (acts.includes('auto')) await page.click('[data-testid=arena-auto]') // leave the server idle
      if (acts.includes('evallive')) await page.getByTestId('eval-stop').click()
      if (acts.includes('drun')) await page.getByTestId('gen-cancel').click()
      if (split) {
        for (const el of await page.locator('section[id]').all()) {
          const id = await el.getAttribute('id')
          const f = join(out, `${name}-${theme}-${id}@2x.png`)
          await el.screenshot({ path: f })
          console.log(f)
        }
      }
    }
    await ctx.close()
  }
} finally {
  for (const f of shotsCleanup) await f()
  if (evolveUsed) await endEvolutions(url).catch(() => {})
  if (trainUsed) cleanupTrain()
  if (specs.some((s) => s.startsWith('/runs'))) (await import('node:fs')).rmSync(join(repoRoot, 'datasets', 'shots_runs_live'), { recursive: true, force: true })
  await browser.close()
  await stop()
}
