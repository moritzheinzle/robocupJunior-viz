// Helpers for the Train/Tester e2e specs and shots: a tiny Fast 2D dataset and a tiny training run through the real API.
// Everything lands under the gitignored datasets/ and runs/ (the ONNX goes to models/ and is removed again by cleanup()).
// Keep this file to erasable TypeScript syntax: Node runs it directly (type stripping).
import { rmSync } from 'node:fs'
import { join } from 'node:path'
import { repoRoot } from './server.ts'

export const FIXTURE_DS = 'e2e_d3_ds'
export const FIXTURE_ONNX = 'models/e2e_d3_tiny.onnx'

interface Job {
  id: string
  state: string
  run_id: string | null
  error: string | null
}

async function call<T>(base: string, method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${base}${path}`, { method, headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
  if (!res.ok) throw new Error(`${method} ${path} -> ${res.status} ${await res.text()}`)
  return (await res.json()) as T
}

export async function waitJob(base: string, id: string, timeoutMs = 180_000): Promise<Job> {
  const end = Date.now() + timeoutMs
  for (;;) {
    const j = await call<Job>(base, 'GET', `/api/jobs/${id}`)
    if (!['queued', 'running'].includes(j.state)) return j
    if (Date.now() > end) throw new Error(`job ${id} did not finish`)
    await new Promise((r) => setTimeout(r, 300))
  }
}

/** Create the tiny dataset if it is missing (300 samples, 32 px, 5 classes). */
export async function ensureDataset(base: string): Promise<void> {
  const list = await call<{ name: string }[]>(base, 'GET', '/api/datasets')
  if (list.some((d) => d.name === FIXTURE_DS)) return
  await call(base, 'PATCH', '/api/settings', { data: { generate: { mode: 'fast2d', out_dir: `datasets/${FIXTURE_DS}`, samples: 300, size: 32, append: false } } })
  const job = await call<Job>(base, 'POST', '/api/data/generate')
  const done = await waitJob(base, job.id)
  if (done.state !== 'succeeded') throw new Error(`dataset generation ${done.state}: ${done.error}`)
}

/** Point the `train` settings at the fixture dataset and start a training job (does not wait). */
export async function startTinyTraining(base: string, epochs: number): Promise<Job> {
  await ensureDataset(base)
  await call(base, 'PATCH', '/api/settings', { train: { dataset: FIXTURE_DS, input_size: 32, epochs, batch_size: 32, patience: 0, auto_name: false, out_onnx: FIXTURE_ONNX } })
  return call<Job>(base, 'POST', '/api/train')
}

export async function trainToCompletion(base: string, epochs = 4): Promise<Job> {
  const job = await startTinyTraining(base, epochs)
  const done = await waitJob(base, job.id)
  if (done.state !== 'succeeded') throw new Error(`training ${done.state}: ${done.error}`)
  return done
}

export function cleanup(): void {
  rmSync(join(repoRoot, 'datasets', FIXTURE_DS), { recursive: true, force: true })
  for (const ext of ['.onnx', '.labels.json']) rmSync(join(repoRoot, 'models', `e2e_d3_tiny${ext}`), { force: true })
  rmSync(join(repoRoot, 'models', 'presets', 'e2e_d3_preset.json'), { force: true })
}
