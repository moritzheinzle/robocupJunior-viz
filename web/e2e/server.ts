// Starts the real Python server (`rcj-sim-web --port 0`) on a free port with a throwaway state dir and the sample maze.
// It serves the built web/dist, so run `npm run build` first. Used by the Playwright specs and by e2e/shots.mjs.
// Keep this file to erasable TypeScript syntax: Node runs it directly (type stripping).
import { spawn, type ChildProcess } from 'node:child_process'
import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
export const repoRoot = resolve(here, '..', '..')

export interface RunningServer {
  url: string
  /** The throwaway runs dir (seeded before start when `seed` is given). */
  runsDir: string
  stop: () => Promise<void>
}

export async function startServer(opts: { maze?: string; timeoutMs?: number; /** Write run directories before the server scans them. */ seed?: (runsDir: string) => void; /** Start `e2e/fake_robot_server.py` (fake CM5 + fake ssh/scp, localhost only) instead of the normal server. */ fakeRobot?: boolean } = {}): Promise<RunningServer> {
  if (!existsSync(join(repoRoot, 'web', 'dist', 'index.html'))) {
    throw new Error('web/dist is missing: run `npm --prefix web run build` first')
  }
  const dir = mkdtempSync(join(tmpdir(), 'rcj-e2e-'))
  if (opts.seed) opts.seed(join(dir, 'runs'))
  const common = ['--port', '0', '--state-dir', join(dir, 'state'), '--runs-dir', join(dir, 'runs'), '--maze', opts.maze ?? 'assets/sample_maze.json']
  const proc: ChildProcess = spawn('uv', opts.fakeRobot ? ['run', 'python', 'web/e2e/fake_robot_server.py', ...common] : ['run', 'rcj-sim-web', ...common], {
    cwd: repoRoot,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: opts.fakeRobot ? { ...process.env, RCJ_E2E_FAKE_ROBOT: '1' } : process.env,
  })
  let log = ''
  let exited = false
  proc.on('exit', () => {
    exited = true
  })
  const url = await new Promise<string>((resolveUrl, reject) => {
    const timer = setTimeout(() => reject(new Error(`rcj-sim-web did not print its port in time:\n${log}`)), opts.timeoutMs ?? 120_000)
    const onData = (d: Buffer) => {
      log += d.toString()
      const m = /listening on (http:\/\/\S+)/.exec(log)
      if (m) {
        clearTimeout(timer)
        resolveUrl(m[1])
      }
    }
    proc.stdout!.on('data', onData)
    proc.stderr!.on('data', (d: Buffer) => {
      log += d.toString()
    })
    proc.on('exit', (code) => {
      clearTimeout(timer)
      reject(new Error(`rcj-sim-web exited early (${code}):\n${log}`))
    })
  })
  // uvicorn runs the lifespan (engine start: GL context, textures) before it accepts connections.
  const deadline = Date.now() + (opts.timeoutMs ?? 120_000)
  for (;;) {
    try {
      if ((await fetch(`${url}/api/meta`)).ok) break
    } catch {
      /* not up yet */
    }
    if (exited) throw new Error(`rcj-sim-web died during startup:\n${log}`)
    if (Date.now() > deadline) throw new Error(`rcj-sim-web did not become ready:\n${log}`)
    await new Promise((r) => setTimeout(r, 200))
  }
  return {
    url,
    runsDir: join(dir, 'runs'),
    stop: async () => {
      if (!exited) {
        proc.kill('SIGINT')
        await new Promise<void>((r) => {
          const t = setTimeout(() => {
            proc.kill('SIGKILL')
            r()
          }, 8000)
          proc.on('exit', () => {
            clearTimeout(t)
            r()
          })
        })
      }
      rmSync(dir, { recursive: true, force: true })
    },
  }
}
