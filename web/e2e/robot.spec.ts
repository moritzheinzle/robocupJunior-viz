import { expect, test as base, type Page } from '@playwright/test'
import { api, configure, fake, HOST, info, startRobotServer, TRAIN_RUN } from './robot-fixture.ts'
import type { RunningServer } from './server.ts'

// The real app against a fake CM5 on 127.0.0.1 and recording fake ssh/scp (e2e/fake_robot_server.py). A fresh server per test:
// no state, job or run leaks between tests, so the order does not matter. Nothing here can reach a real robot.
let server: RunningServer
base.beforeEach(async () => {
  server = await startRobotServer()
})
base.afterEach(async () => {
  await server?.stop()
})
const test = base
const u = (p: string) => `${server.url}${p}`
const tid = (page: Page, id: string) => page.getByTestId(id)
const state = (page: Page, ep: 'vision' | 'calib') => tid(page, `link-${ep}-state`)

type Status = { vision: { polling: boolean; state: string }; calib: { polling: boolean; state: string }; streamer: { running: boolean | null } }
const status = async () => (await api<Status>(server.url, 'GET', '/api/robot/status')).data
const ssh = async () => (await info(server.url)).ssh
const calibCount = async () => (await api<{ count: number }>(server.url, 'GET', '/api/robot/calib/status')).data.count

test('a fresh install shows the setup state and contacts nothing', async ({ page }) => {
  await page.goto(u('/robot'))
  await expect(page).toHaveURL(/\/robot\/overview/)
  await expect(tid(page, 'robot-setup')).toContainText('No robot is set up')
  await expect(tid(page, 'robot-host')).toHaveValue('')
  await expect(tid(page, 'robot-links')).toHaveCount(0)
  await expect(tid(page, 'robot-power')).toHaveCount(0)

  // the server's validation error is shown, nothing is saved
  await tid(page, 'robot-host').fill('bad host;x')
  await tid(page, 'robot-save').click()
  await expect(tid(page, 'robot-connection-error')).toContainText(/host/i)
  expect((await api<{ robot: { connection: { host: string } } }>(server.url, 'GET', '/api/settings')).data.robot.connection.host).toBe('')

  // a valid host is saved, but saving never connects
  await tid(page, 'robot-host').fill(HOST)
  await tid(page, 'robot-save').click()
  await expect(tid(page, 'robot-connection-note')).toContainText('Nothing is contacted until you press Connect')
  await expect(tid(page, 'robot-setup')).toHaveCount(0)
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'disconnected')
  await page.waitForTimeout(800)
  const i = await info(server.url)
  expect(i.cm5_counts).toEqual({})
  expect(i.ssh).toEqual([])
  expect((await status()).vision.polling).toBe(false)
})

test('connect, live telemetry and the vision stream, then explicit disconnect', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot'))
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'disconnected')
  expect((await info(server.url)).cm5_counts).toEqual({}) // loading the page contacts nothing
  await tid(page, 'connect-vision').click()
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'connected')
  await expect(tid(page, 'tele-vision')).toContainText('3.5 ms')
  await expect(page.locator('[data-stream="robot.vision"][data-ready="1"]')).toBeVisible()
  await expect(tid(page, 'vision-stage')).toHaveAttribute('data-frame', 'live')
  await expect(tid(page, 'vision-tag')).toBeVisible()
  // the other endpoint is untouched
  expect((await status()).calib.polling).toBe(false)
  await tid(page, 'disconnect-vision').click()
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'disconnected')
  await expect(tid(page, 'tele-vision')).toHaveCount(0)
  await expect(tid(page, 'vision-stage')).toHaveAttribute('data-frame', 'off')
  expect((await status()).vision.polling).toBe(false)
})

test('editing the host while connected disconnects first and never reconnects by itself', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot'))
  await tid(page, 'connect-vision').click()
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'connected')
  await tid(page, 'robot-user').fill('someoneelse')
  await tid(page, 'robot-host').fill('localhost')
  await tid(page, 'robot-save').click()
  await expect(tid(page, 'robot-connection-note')).toContainText('disconnected because its address changed')
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'disconnected')
  expect((await status()).vision.polling).toBe(false)
})

test('a robot that does not answer is Failed with the error and a retry hint, never live', async ({ page }) => {
  const i = await configure(server.url, { vision_port: (await info(server.url)).closed_port })
  expect(i.cm5_port).toBeGreaterThan(0)
  await page.goto(u('/robot'))
  await tid(page, 'connect-vision').click()
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'failed')
  await expect(tid(page, 'link-vision-error')).not.toBeEmpty()
  await expect(tid(page, 'link-vision-detail')).toContainText('Cannot reach')
  await expect(tid(page, 'tele-vision')).toHaveCount(0)
  await expect(tid(page, 'vision-stage')).toHaveAttribute('data-frame', 'off')
})

test('a robot that goes away turns Failed and hides its telemetry', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot'))
  await tid(page, 'connect-vision').click()
  await expect(tid(page, 'tele-vision')).toBeVisible()
  await fake(server.url, 'cm5', { action: 'stop' })
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'failed', { timeout: 15_000 })
  await expect(tid(page, 'tele-vision')).toHaveCount(0)
  await expect(tid(page, 'link-vision-error')).not.toBeEmpty()
  // explicit disconnect still works from the failed state
  await tid(page, 'disconnect-vision').click()
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'disconnected')
})

test('when updates stop arriving the link turns Stale by itself and telemetry is not shown as live', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot'))
  await tid(page, 'connect-vision').click()
  await expect(tid(page, 'tele-vision')).toBeVisible()
  await fake(server.url, 'freeze', { on: true })
  await expect(state(page, 'vision')).toHaveAttribute('data-state', 'stale', { timeout: 15_000 })
  await expect(tid(page, 'tele-vision')).toHaveCount(0)
  await expect(tid(page, 'tele-vision-stale')).toContainText('Telemetry hidden')
  await expect(tid(page, 'link-vision-detail')).toContainText('not live')
  await expect(tid(page, 'vision-stage')).toHaveAttribute('data-frame', 'off')
})

test('JSON-only mode and a missing frame are named, not shown as a black box', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot'))
  await tid(page, 'connect-vision').click()
  await expect(tid(page, 'vision-stage')).toHaveAttribute('data-frame', 'live')
  await page.getByRole('radio', { name: 'JSON' }).click()
  await expect(tid(page, 'vision-stage')).toHaveAttribute('data-frame', 'json-only')
  await expect(tid(page, 'vision-msg')).toContainText('JSON-only')
  await expect(tid(page, 'streamer-result')).toContainText(/Mode/)
})

test('streamer start, refresh and stop over SSH, with busy state and log tail', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot'))
  expect(await ssh()).toEqual([])
  await tid(page, 'streamer-refresh').click()
  await expect(tid(page, 'streamer-state')).toHaveAttribute('data-running', 'false')
  await expect(tid(page, 'streamer-log')).toContainText('fake streamer log line 1')
  await fake(server.url, 'ssh', { delay: 1.2 })
  await tid(page, 'streamer-start').click()
  await expect(tid(page, 'streamer-start')).toHaveAttribute('aria-busy', 'true')
  await expect(tid(page, 'streamer-stop')).toBeDisabled()
  await expect(tid(page, 'streamer-state')).toHaveAttribute('data-running', 'true')
  await expect(tid(page, 'streamer-result')).toContainText('Started')
  await fake(server.url, 'ssh', { delay: 0 })
  await tid(page, 'streamer-stop').click()
  await expect(tid(page, 'streamer-state')).toHaveAttribute('data-running', 'false')
  const texts = (await ssh()).map((c) => c.text)
  expect(texts.some((t) => t.includes('nohup ./rcj_vision_stream'))).toBe(true)
  expect(texts.some((t) => t.includes('killall rcj_vision_stream') && !t.includes('nohup'))).toBe(true)
})

test('a failing streamer action is shown inline', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot'))
  await fake(server.url, 'ssh', { fail_match: 'killall' })
  await tid(page, 'streamer-stop').click()
  await expect(tid(page, 'streamer-result')).toHaveAttribute('data-ok', 'false')
  await expect(tid(page, 'streamer-result')).toContainText(/failed/i)
})

// -- deploy ----------------------------------------------------------------------------------------------------------------------

async function deployFormModelAndVision(page: Page) {
  await page.getByRole('tab', { name: 'Deploy' }).click()
  await page.getByRole('switch', { name: 'Vision pipeline' }).click()
  await expect(page.getByRole('combobox', { name: 'Model' })).toContainText('robot-train')
}

test('deploy: one job with live per-step status, a log, and a restart note after a vision deploy', async ({ page }) => {
  await configure(server.url)
  await fake(server.url, 'ssh', { delay: 0.5 })
  await page.goto(u('/robot/deploy'))
  await deployFormModelAndVision(page)
  await tid(page, 'deploy-start').click()
  await expect(tid(page, 'deploy-job')).toHaveAttribute('data-state', 'running')
  await expect(tid(page, 'deploy-steps').locator('[data-status="running"]')).toHaveCount(1)
  await expect(tid(page, 'deploy-cancel')).toBeVisible()
  await expect(tid(page, 'deploy-start')).toBeDisabled()
  await expect(tid(page, 'deploy-job')).toHaveAttribute('data-state', 'succeeded', { timeout: 60_000 })
  const steps = tid(page, 'deploy-steps').locator('li')
  expect(await steps.count()).toBeGreaterThanOrEqual(3)
  await expect(tid(page, 'deploy-steps').locator('[data-status="ok"]')).toHaveCount(await steps.count())
  await expect(tid(page, 'deploy-log')).toContainText('[fake ssh]')
  await expect(tid(page, 'deploy-restart-note')).toContainText('keeps using the old one')
  const calls = await ssh()
  expect(calls.some((c) => c.kind === 'scp' && c.files.some((f) => f.endsWith('.onnx')))).toBe(true)
  expect(calls.some((c) => c.text.includes('g++'))).toBe(true)
  // the run is recorded and the pipeline chip knows it
  await expect(tid(page, 'deploy-history')).toBeVisible()
})

test('deploy: a failing step is named, later steps do not run', async ({ page }) => {
  await configure(server.url)
  await fake(server.url, 'ssh', { fail_match: 'g++' })
  await page.goto(u('/robot/deploy'))
  await deployFormModelAndVision(page)
  await tid(page, 'deploy-start').click()
  await expect(tid(page, 'deploy-job')).toHaveAttribute('data-state', 'failed', { timeout: 60_000 })
  const failed = tid(page, 'deploy-steps').locator('[data-status="failed"]')
  await expect(failed).toHaveCount(1)
  await expect(tid(page, 'deploy-failure')).toContainText('failed')
  const label = (await failed.locator('span').nth(1).textContent()) ?? ''
  expect(label.length).toBeGreaterThan(3)
  await expect(tid(page, 'deploy-failure')).toContainText(label)
  await expect(tid(page, 'deploy-restart-note')).toHaveCount(0)
  // the button is usable again
  await expect(tid(page, 'deploy-start')).toBeEnabled()
})

test('deploy: cancel stops the job and says a remote compile may still be running', async ({ page }) => {
  await configure(server.url)
  await fake(server.url, 'ssh', { block_match: 'g++' })
  await page.goto(u('/robot/deploy'))
  await deployFormModelAndVision(page)
  await tid(page, 'deploy-start').click()
  await expect(tid(page, 'deploy-job')).toContainText('may keep running there')
  await expect.poll(async () => (await ssh()).some((c) => c.text.includes('g++'))).toBe(true)
  await tid(page, 'deploy-cancel').click()
  await expect(tid(page, 'deploy-job')).toHaveAttribute('data-state', 'cancelled', { timeout: 30_000 })
  await expect(tid(page, 'deploy-cancelled')).toContainText('may still finish')
  await expect(tid(page, 'deploy-steps').locator('[data-status="cancelled"], [data-status="skipped"]').first()).toBeVisible()
})

test('deploy: 409 while another SSH action runs, and 404 for a model that vanished, are shown inline', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot/overview'))
  await fake(server.url, 'ssh', { delay: 2.5 })
  await tid(page, 'streamer-refresh').click() // holds the SSH lock for a while
  await page.getByRole('tab', { name: 'Deploy' }).click()
  await expect(page.getByRole('combobox', { name: 'Model' })).toContainText('robot-train')
  await tid(page, 'deploy-start').click()
  await expect(tid(page, 'deploy-error')).toContainText('409')
  await expect(tid(page, 'deploy-error')).toContainText(/another SSH action/i)
  await fake(server.url, 'ssh', { delay: 0 })
  await expect.poll(async () => (await status()).streamer.running).not.toBeUndefined()
  // the model disappears between listing and deploying
  await page.waitForTimeout(2800)
  expect((await api(server.url, 'DELETE', `/api/runs/${TRAIN_RUN}`)).status).toBe(200)
  await tid(page, 'deploy-start').click()
  await expect(tid(page, 'deploy-error')).toContainText('404')
})

test('deploy needs a host: the button explains why it is disabled', async ({ page }) => {
  await page.goto(u('/robot/deploy'))
  await expect(tid(page, 'deploy-unconfigured')).toBeVisible()
  await expect(tid(page, 'deploy-start')).toBeDisabled()
  await expect(tid(page, 'deploy-form')).toContainText('Set the robot host')
})

// -- calibration -----------------------------------------------------------------------------------------------------------------

async function openCalibrate(page: Page) {
  await page.goto(u('/robot/overview'))
  await tid(page, 'connect-calib').click()
  await expect(state(page, 'calib')).toHaveAttribute('data-state', 'connected')
  await page.getByRole('tab', { name: 'Calibrate' }).click()
  await expect(page.locator('[data-stream="robot.calib"][data-ready="1"]')).toBeVisible()
}

test('calibration: live corners, capture, run, result, and an explicit named apply with before/after', async ({ page }) => {
  await configure(server.url)
  await openCalibrate(page)
  await expect(tid(page, 'calib-found')).toHaveText('Board found')
  await expect(page.locator('[data-stream="robot.calib"] svg circle').first()).toBeVisible()
  await expect(tid(page, 'calib-count')).toHaveAttribute('data-count', '0')
  const lensBefore = (await api<{ arena: { lens: { fov_deg: number } } }>(server.url, 'GET', '/api/settings')).data.arena.lens

  for (let n = 0; n < 8; n++) {
    await fake(server.url, 'view', { i: n })
    await page.waitForTimeout(250)
    await tid(page, 'calib-capture-btn').click()
    await expect(tid(page, 'calib-count')).toHaveAttribute('data-count', String(n + 1))
  }
  await expect(tid(page, 'calib-count')).toContainText('enough to calibrate')
  await tid(page, 'calib-run-btn').click()
  await expect(tid(page, 'calib-job-state')).toContainText('succeeded', { timeout: 60_000 })
  const result = tid(page, 'calib-result')
  await expect(tid(page, 'calib-rms')).toContainText('px')
  await expect(tid(page, 'calib-fov')).toContainText('°')
  const runId = (await result.getAttribute('data-run')) ?? ''
  expect(runId).toContain('calib')
  // nothing was applied by running it
  expect((await api<{ arena: { lens: { fov_deg: number } } }>(server.url, 'GET', '/api/settings')).data.arena.lens.fov_deg).toBe(lensBefore.fov_deg)
  await expect(tid(page, 'calib-applied')).toHaveCount(0)

  await tid(page, 'calib-apply').click()
  const dlg = tid(page, 'apply-dialog')
  await expect(page.getByRole('dialog')).toContainText(runId)
  await expect(dlg.locator('table')).toContainText('FOV')
  await tid(page, 'apply-cancel').click()
  expect((await api<{ arena: { lens: { fov_deg: number } } }>(server.url, 'GET', '/api/settings')).data.arena.lens.fov_deg).toBe(lensBefore.fov_deg)

  await tid(page, 'calib-apply').click()
  await tid(page, 'apply-confirm').click()
  await expect(tid(page, 'calib-applied')).toHaveAttribute('data-run', runId)
  const after = (await api<{ arena: { lens: { fov_deg: number } } }>(server.url, 'GET', '/api/settings')).data.arena.lens
  expect(after.fov_deg).not.toBe(lensBefore.fov_deg)
  await expect(tid(page, 'calib-applied').locator('table')).toContainText(lensBefore.fov_deg.toFixed(2))
})

test('calibration: capture without a board needs the deliberate force, and clear asks first', async ({ page }) => {
  await configure(server.url)
  await openCalibrate(page)
  await fake(server.url, 'view', { blank: true })
  await expect(tid(page, 'calib-found')).toHaveText('No board', { timeout: 10_000 })
  await tid(page, 'calib-capture-btn').click()
  await expect(tid(page, 'calib-error')).toContainText('409')
  expect(await calibCount()).toBe(0)
  // forcing is a separate, confirmed action
  await tid(page, 'calib-force').click()
  await expect(page.getByRole('dialog')).toContainText('without a detected board')
  await page.getByRole('button', { name: 'Cancel' }).click()
  expect(await calibCount()).toBe(0)
  await tid(page, 'calib-force').click()
  await page.getByRole('button', { name: 'Capture anyway' }).click()
  await expect(tid(page, 'calib-count')).toHaveAttribute('data-count', '1')
  // clear: cancel keeps, confirm deletes
  await tid(page, 'calib-clear').click()
  await page.getByRole('button', { name: 'Cancel' }).click()
  expect(await calibCount()).toBe(1)
  await tid(page, 'calib-clear').click()
  await page.getByRole('button', { name: 'Clear images' }).click()
  await expect(tid(page, 'calib-count')).toHaveAttribute('data-count', '0')
})

test('auto-capture takes distinct views only, and stops when the tab is left', async ({ page }) => {
  await configure(server.url)
  await openCalibrate(page)
  await fake(server.url, 'cycle', { every_s: 1.4 })
  await page.getByRole('switch', { name: 'Auto-capture' }).click()
  await expect(tid(page, 'calib-auto-hint')).toBeVisible()
  await expect.poll(calibCount, { timeout: 30_000 }).toBeGreaterThanOrEqual(3)
  await page.getByRole('tab', { name: 'Overview' }).click()
  await page.waitForTimeout(500)
  const n = await calibCount()
  await page.waitForTimeout(3500) // two more view changes would have been captured
  expect(await calibCount()).toBe(n)
  await page.getByRole('tab', { name: 'Calibrate' }).click()
  await expect(page.getByRole('switch', { name: 'Auto-capture' })).toHaveAttribute('aria-checked', 'false')
})

test('auto-capture stops on a capture error and says why', async ({ page }) => {
  await configure(server.url)
  await openCalibrate(page)
  await tid(page, 'calib-capture-btn').click()
  await expect(tid(page, 'calib-count')).toHaveAttribute('data-count', '1')
  // another square size: the stored set belongs to a different board, so the next capture is refused with 409
  expect((await api(server.url, 'PATCH', '/api/settings', { robot: { calib_board: { square_mm: 30 } } })).status).toBe(200)
  await fake(server.url, 'cycle', { every_s: 1.4 })
  await page.getByRole('switch', { name: 'Auto-capture' }).click()
  await expect(tid(page, 'calib-error')).toContainText('Auto-capture stopped', { timeout: 20_000 })
  await expect(page.getByRole('switch', { name: 'Auto-capture' })).toHaveAttribute('aria-checked', 'false')
  expect(await calibCount()).toBe(1)
})

// -- power -----------------------------------------------------------------------------------------------------------------------

const rebootCalls = async () => (await ssh()).filter((c) => /reboot|poweroff/.test(c.text))

test('power: the dialog names action and host, and Cancel sends nothing', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot/overview'))
  await tid(page, 'power-reboot').click()
  const dlg = page.getByRole('dialog')
  await expect(dlg).toContainText('Reboot')
  await expect(tid(page, 'power-host')).toHaveText(HOST)
  await expect(tid(page, 'power-dialog')).toHaveAttribute('data-phase', 'ready')
  await tid(page, 'power-cancel').click()
  await expect(dlg).toHaveCount(0)
  expect(await rebootCalls()).toEqual([])
  const i = await info(server.url)
  expect(i.cm5_posts).toEqual([])
  expect(i.ssh).toEqual([])
})

test('power: confirm sends exactly one command; the token never reaches the URL, storage or console', async ({ page }) => {
  await configure(server.url)
  const logs: string[] = []
  page.on('console', (m) => logs.push(m.text()))
  let token = ''
  page.on('response', async (r) => {
    if (r.url().endsWith('/api/robot/power') && r.request().method() === 'POST') {
      const b = (await r.json().catch(() => null)) as { token?: string } | null
      if (b?.token) token = b.token
    }
  })
  await page.goto(u('/robot/overview'))
  await tid(page, 'power-shutdown').click()
  await expect(tid(page, 'power-dialog')).toHaveAttribute('data-phase', 'ready')
  await expect.poll(() => token.length).toBeGreaterThan(20)
  expect(await rebootCalls()).toEqual([]) // asking for the token sends nothing
  await tid(page, 'power-confirm').click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  const calls = await rebootCalls()
  expect(calls).toHaveLength(1)
  expect(calls[0].text).toContain('poweroff')
  expect(page.url()).not.toContain(token)
  const stored = await page.evaluate(() => JSON.stringify([{ ...localStorage }, { ...sessionStorage }]))
  expect(stored).not.toContain(token)
  expect(logs.join('\n')).not.toContain(token)
  expect(await page.content()).not.toContain(token)
})

test('power: an expired token (403) asks again and never retries by itself', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot/overview'))
  await tid(page, 'power-reboot').click()
  await expect(tid(page, 'power-dialog')).toHaveAttribute('data-phase', 'ready')
  await fake(server.url, 'clock', { advance_s: 40 }) // the server clock passes the 30 s lifetime; the browser does not know yet
  await tid(page, 'power-confirm').click()
  await expect(tid(page, 'power-dialog')).toHaveAttribute('data-phase', 'expired')
  await expect(tid(page, 'power-error')).toContainText('Ask again')
  await page.waitForTimeout(800)
  expect(await rebootCalls()).toEqual([]) // no automatic retry
  await tid(page, 'power-again').click()
  await expect(tid(page, 'power-dialog')).toHaveAttribute('data-phase', 'ready')
  expect(await rebootCalls()).toEqual([])
  await tid(page, 'power-confirm').click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  expect(await rebootCalls()).toHaveLength(1)
})

test('power: the dialog expires on its own after the token lifetime', async ({ page }) => {
  await configure(server.url)
  await page.clock.install()
  await page.goto(u('/robot/overview'))
  await tid(page, 'power-restart').click()
  await expect(tid(page, 'power-dialog')).toHaveAttribute('data-phase', 'ready')
  await page.clock.fastForward(31_000)
  await expect(tid(page, 'power-dialog')).toHaveAttribute('data-phase', 'expired')
  await expect(tid(page, 'power-confirm')).toHaveCount(0)
  expect(await rebootCalls()).toEqual([])
})

test('power: palette commands open the same confirm dialog and execute nothing', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot/calibrate'))
  await page.keyboard.press('Control+k')
  await page.keyboard.type('robot: reboot')
  await page.keyboard.press('Enter')
  await expect(tid(page, 'power-dialog')).toHaveAttribute('data-action', 'reboot')
  await expect(page).toHaveURL(/\/robot\/overview/)
  expect(await rebootCalls()).toEqual([])
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  expect(await rebootCalls()).toEqual([])
  expect((await info(server.url)).cm5_posts).toEqual([])
})

// -- commands and hotkeys ---------------------------------------------------------------------------------------------------------

test('palette navigation and the section hotkeys', async ({ page }) => {
  await configure(server.url)
  await page.goto(u('/robot/overview'))
  await page.keyboard.press('Control+k')
  await page.keyboard.type('Go to Robot: Deploy')
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/\/robot\/deploy/)
  await page.getByRole('tab', { name: 'Overview' }).click()
  expect(await ssh()).toEqual([])
  await page.keyboard.press('r') // refresh streamer
  await expect.poll(async () => (await ssh()).some((c) => c.text.includes('pidof'))).toBe(true)
})

test('calibration: From folder runs offline without a robot connection and does not apply @heavy', async ({ page }) => {
  await page.goto(u('/robot/overview'))
  await page.getByRole('tab', { name: 'Calibrate' }).click()
  const lensBefore = (await api<{ arena: { lens: { fov_deg: number } } }>(server.url, 'GET', '/api/settings')).data.arena.lens.fov_deg
  await expect(tid(page, 'calib-folder')).toBeVisible()
  await tid(page, 'calib-folder-btn').click()
  await expect(tid(page, 'calib-job-state')).toContainText('succeeded', { timeout: 120_000 })
  await expect(tid(page, 'calib-rms')).toContainText('px')
  await expect(tid(page, 'calib-applied')).toHaveCount(0)
  expect((await api<{ arena: { lens: { fov_deg: number } } }>(server.url, 'GET', '/api/settings')).data.arena.lens.fov_deg).toBe(lensBefore)
})
