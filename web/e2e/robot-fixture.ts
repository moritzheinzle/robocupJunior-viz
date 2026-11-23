// Helpers for the Robot e2e specs and shots. The server is `e2e/fake_robot_server.py`: the real app on 127.0.0.1 with a fake CM5
// (HTTP) and recording fake ssh/scp. Nothing here can reach another machine, run a power command or deploy anywhere.
// Keep this file to erasable TypeScript syntax: Node runs it directly (type stripping).
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { startServer, type RunningServer } from './server.ts'

export const TRAIN_RUN = '2026-10-01T11-00-00_train_robo'
export const HOST = '127.0.0.1'

/** A succeeded train run with a model artifact (placeholder bytes: the deploy only copies it). */
export function seedRobot(runsDir: string): void {
  const dir = join(runsDir, TRAIN_RUN)
  mkdirSync(join(dir, 'artifacts'), { recursive: true })
  const rec = { id: TRAIN_RUN, kind: 'train', name: 'robot-train', status: 'succeeded', created: 1_760_003_600, ended: 1_760_003_660, config: {}, summary: {}, parents: [], tags: [], notes: '', git: { sha: 'abc123def456', dirty: false }, inputs: {} }
  writeFileSync(join(dir, 'run.json'), JSON.stringify(rec, null, 2))
  writeFileSync(join(dir, 'artifacts', 'model.onnx'), 'onnx-bytes-for-e2e')
  writeFileSync(join(dir, 'artifacts', 'labels.json'), '{"classes": ["H", "S", "U"]}')
}

export interface RobotInfo {
  cm5_port: number
  closed_port: number
  ssh: { kind: string; target: string; text: string; files: string[] }[]
  cm5_posts: { path: string; body: Record<string, unknown> }[]
  cm5_counts: Record<string, number>
  views: number
}

/** A fresh fake-robot server per call: state never leaks between tests. */
export const startRobotServer = (): Promise<RunningServer> => startServer({ fakeRobot: true, seed: seedRobot })

export async function fake<T = unknown>(base: string, path: string, body: unknown = {}): Promise<T> {
  const res = await fetch(`${base}/__fake/${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
  if (!res.ok) throw new Error(`fake ${path} -> ${res.status}`)
  return (await res.json()) as T
}

export const info = (base: string) => fake<RobotInfo>(base, 'info')

export async function api<T = unknown>(base: string, method: string, path: string, body?: unknown): Promise<{ status: number; data: T }> {
  const res = await fetch(`${base}${path}`, { method, headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
  return { status: res.status, data: (await res.json().catch(() => null)) as T }
}

/** Save the connection to the fake CM5 (host 127.0.0.1) through the real settings API. Does not connect. */
export async function configure(base: string, over: Record<string, unknown> = {}): Promise<RobotInfo> {
  const i = await info(base)
  const r = await api(base, 'PATCH', '/api/settings', { robot: { connection: { host: HOST, ssh_user: 'e2e', vision_port: i.cm5_port, calib_port: i.cm5_port, ...over } } })
  if (r.status !== 200) throw new Error(`configure failed: ${r.status}`)
  return i
}

export async function waitFor<T>(fn: () => Promise<T | false | null | undefined>, timeoutMs = 20_000, what = 'condition'): Promise<T> {
  const end = Date.now() + timeoutMs
  for (;;) {
    const v = await fn()
    if (v) return v
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}`)
    await new Promise((r) => setTimeout(r, 150))
  }
}
