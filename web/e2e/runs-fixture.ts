// Seeds a throwaway runs dir for the Runs e2e specs and shots: ~130 runs (pagination), two trainings with metrics and
// artifacts, lineage (children, a missing parent), mixed kinds and a spread of statuses. Written before the server starts.
// Keep this file to erasable TypeScript syntax: Node runs it directly (type stripping).
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { deflateSync } from 'node:zlib'

export const BASE = 1_760_000_000 // fixed epoch seconds: ids and order are the same on every run

export const IDS = {
  a: '2026-10-01T10-00-00_train_aaaa',
  b: '2026-10-01T11-00-00_train_bbbb',
  child: '2026-10-01T12-00-00_eval_cccc',
  orphan: '2026-10-01T13-00-00_deploy_dddd',
  evolve: '2026-10-01T14-00-00_evolve_eeee',
  failed: '2026-10-01T15-00-00_train_ffff',
  cancelled: '2026-10-01T16-00-00_dataset_gggg',
  c: '2026-10-01T17-00-00_train_hhhh',
  d: '2026-10-01T18-00-00_train_iiii',
  long: '2026-10-01T19-00-00_evolve_jjjj',
}

interface Seed {
  id: string
  kind: string
  name: string
  status?: string
  created: number
  ended?: number | null
  config?: Record<string, unknown>
  summary?: Record<string, unknown>
  parents?: string[]
  tags?: string[]
  notes?: string
  inputs?: Record<string, unknown>
  metrics?: Record<string, unknown>[]
  artifacts?: Record<string, string | Uint8Array>
}

function png(w: number, h: number): Uint8Array {
  const raw = Buffer.alloc((w * 3 + 1) * h)
  for (let y = 0; y < h; y++) {
    raw[y * (w * 3 + 1)] = 0
    for (let x = 0; x < w; x++) {
      const v = ((x >> 3) + (y >> 3)) % 2 ? 230 : 40
      const o = y * (w * 3 + 1) + 1 + x * 3
      raw[o] = raw[o + 1] = raw[o + 2] = v
    }
  }
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    return c >>> 0
  })
  const crc = (b: Buffer) => {
    let c = 0xffffffff
    for (const x of b) c = crcTable[(c ^ x) & 255] ^ (c >>> 8)
    return (c ^ 0xffffffff) >>> 0
  }
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4)
    len.writeUInt32BE(data.length)
    const td = Buffer.concat([Buffer.from(type), data])
    const c = Buffer.alloc(4)
    c.writeUInt32BE(crc(td))
    return Buffer.concat([len, td, c])
  }
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(w, 0)
  ihdr.writeUInt32BE(h, 4)
  ihdr[8] = 8
  ihdr[9] = 2
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))])
}

function write(root: string, r: Seed): void {
  const dir = join(root, r.id)
  mkdirSync(join(dir, 'artifacts'), { recursive: true })
  const rec = { id: r.id, kind: r.kind, name: r.name, status: r.status ?? 'succeeded', created: r.created, ended: r.ended === undefined ? r.created + 90 : r.ended, config: r.config ?? {}, summary: r.summary ?? {}, parents: r.parents ?? [], tags: r.tags ?? [], notes: r.notes ?? '', git: { sha: 'abc123def456', dirty: false }, inputs: r.inputs ?? {} }
  writeFileSync(join(dir, 'run.json'), JSON.stringify(rec, null, 2))
  if (r.metrics) writeFileSync(join(dir, 'metrics.jsonl'), r.metrics.map((m, i) => JSON.stringify({ t: r.created + i, ...m })).join('\n') + '\n')
  for (const [name, body] of Object.entries(r.artifacts ?? {})) {
    mkdirSync(join(dir, 'artifacts', name.split('/').slice(0, -1).join('/')), { recursive: true })
    writeFileSync(join(dir, 'artifacts', name), body)
  }
}

const epochs = (n: number, f: (e: number) => Record<string, unknown>) => Array.from({ length: n }, (_, i) => ({ event: 'epoch', epoch: i + 1, epochs: n, ...f(i + 1) }))

export function seedRuns(root: string): void {
  const train = (id: string, name: string, created: number, lr: number, extra: Partial<Seed> = {}, nullVal = false): Seed => ({
    id,
    kind: 'train',
    name,
    created,
    config: { lr, epochs: 24, batch_size: 32, model: { name: 'cnn_small', width: 32 }, augment: { flip: true } },
    summary: { val_acc: +(0.9 - lr * 3).toFixed(3), epochs: 24 },
    tags: ['baseline', 'cnn'],
    metrics: [
      ...epochs(24, (e) => ({ train_loss: +(1.6 * Math.exp(-e * (0.1 + lr * 8)) + 0.05).toFixed(4), val_loss: nullVal && e % 6 === 0 ? null : +(1.7 * Math.exp(-e * (0.09 + lr * 7)) + 0.12).toFixed(4), train_acc: +(1 - 0.7 * Math.exp(-e * 0.15)).toFixed(4), val_acc: +(0.95 - 0.7 * Math.exp(-e * (0.12 + lr * 5))).toFixed(4) })),
      { event: 'final', val_acc: 0.9 },
    ],
    artifacts: { 'confusion.json': JSON.stringify({ classes: ['a', 'b'], matrix: [[9, 1], [2, 8]] }), 'report.txt': 'epoch 24 val_acc=0.9\n<script>alert(1)</script>\n', 'preview.png': png(96, 96), 'model.onnx': Buffer.alloc(2048, 1), 'page.html': '<script>alert("x")</script>', 'plot.svg': '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>' },
    ...extra,
  })
  const seeds: Seed[] = [
    train(IDS.a, 'cnn baseline', BASE, 0.01, { notes: 'First baseline run.' }),
    train(IDS.b, 'cnn lr 0.02', BASE + 3600, 0.02, { parents: [IDS.a], tags: ['lr-sweep', 'cnn'], config: { lr: 0.02, epochs: 24, batch_size: 64, model: { name: 'cnn_small', width: 48 }, optimizer: 'adam' } }, true),
    train(IDS.c, 'cnn lr 0.03', BASE + 7 * 3600, 0.03, { tags: ['lr-sweep'] }),
    train(IDS.d, 'cnn lr 0.005', BASE + 8 * 3600, 0.005, { tags: ['lr-sweep'] }),
    { id: IDS.child, kind: 'eval', name: 'eval of lr 0.02', created: BASE + 7200, parents: [IDS.b], tags: ['eval'], config: { pipelines: ['P1', 'P5'], max_time: 120 }, summary: { score: 0.81 }, metrics: Array.from({ length: 6 }, (_, i) => ({ step: i, score: 0.5 + i * 0.05 })) },
    { id: IDS.orphan, kind: 'deploy', name: 'deploy to robot', created: BASE + 10_800, parents: ['2026-09-01T00-00-00_train_gone'], tags: ['robot'], summary: { ok: true } },
    { id: IDS.evolve, kind: 'evolve', name: 'cgp run', created: BASE + 14_400, config: { population: 20, backend: 'cgp', model: { name: 'cgp' } }, summary: { fitness: 0.42 }, tags: ['evolve'], metrics: [...Array.from({ length: 30 }, (_, i) => ({ event: 'generation', generation: i, fitness: +(0.1 + i * 0.01).toFixed(3) })), { event: 'final', fitness: 0.42 }] },
    { id: IDS.long, kind: 'evolve', name: 'long cgp run', created: BASE + 25_200, config: { population: 40, backend: 'cgp' }, summary: { fitness: 0.6 }, metrics: Array.from({ length: 700 }, (_, i) => ({ event: 'generation', generation: i, fitness: +(Math.sin(i / 40) * 0.2 + i / 2000).toFixed(4) })) },
    { id: IDS.failed, kind: 'train', name: 'diverged run', status: 'failed', created: BASE + 18_000, config: { lr: 5 }, summary: { error: 'loss is nan' } },
    { id: IDS.cancelled, kind: 'dataset', name: 'big dataset', status: 'cancelled', created: BASE + 21_600, ended: BASE + 21_700, config: { samples: 100000 }, tags: ['data'] },
  ]
  // history for pagination and the list stability checks
  for (let i = 0; i < 120; i++) {
    const kind = ['eval', 'dataset', 'evolve', 'deploy'][i % 4]
    seeds.push({ id: `2026-09-${String(1 + (i % 28)).padStart(2, '0')}T${String(i % 24).padStart(2, '0')}-00-00_${kind}_h${String(i).padStart(3, '0')}`, kind, name: `${kind} history ${i}`, status: i % 9 === 0 ? 'failed' : 'succeeded', created: BASE - 100_000 - i * 1000, tags: i % 5 === 0 ? ['history', 'nightly'] : ['history'], summary: { n: i } })
  }
  for (const s of seeds) write(root, s)
}
