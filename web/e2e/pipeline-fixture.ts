// Seeds a minimal, clean pipeline history for the Pipeline chip e2e spec: dataset -> train -> eval-model, all succeeded,
// each descending from the one before. No deploy run. Erasable TypeScript syntax only (Node type stripping).
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const BASE = 1_760_000_000

export const PIPE_IDS = {
  data: '2026-10-01T10-00-00_dataset_p001',
  train: '2026-10-01T11-00-00_train_p002',
  eval: '2026-10-01T12-00-00_eval-model_p003',
}

export function seedPipeline(root: string): void {
  const write = (id: string, kind: string, created: number, parents: string[]) => {
    const dir = join(root, id)
    mkdirSync(join(dir, 'artifacts'), { recursive: true })
    const rec = { id, kind, name: id, status: 'succeeded', created, ended: created + 60, config: {}, summary: {}, parents, tags: [], notes: '', git: { sha: 'abc123def456', dirty: false }, inputs: {} }
    writeFileSync(join(dir, 'run.json'), JSON.stringify(rec, null, 2))
  }
  write(PIPE_IDS.data, 'dataset', BASE, [])
  write(PIPE_IDS.train, 'train', BASE + 3600, [PIPE_IDS.data])
  write(PIPE_IDS.eval, 'eval-model', BASE + 7200, [PIPE_IDS.data, PIPE_IDS.train])
}
