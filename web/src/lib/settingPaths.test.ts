// @vitest-environment node
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { resolveField } from './useSchemaField'

/** Parity guard: every literal settings path a control binds to must exist in the server's settings schema,
 *  otherwise the control renders "unknown setting" and never reaches the backend. */
const ROOT = join(__dirname, '..', 'features')

function walk(dir: string, out: string[] = []): string[] {
  for (const f of readdirSync(dir)) {
    const p = join(dir, f)
    if (statSync(p).isDirectory()) walk(p, out)
    else if (f.endsWith('.tsx') && !f.includes('.test.')) out.push(p)
  }
  return out
}

describe('settings paths used by controls', () => {
  const found = new Map<string, string>()
  for (const file of walk(ROOT)) {
    const src = readFileSync(file, 'utf8')
    for (const m of src.matchAll(/path="((?:arena|data|train|robot)\.[\w.]+)"/g)) found.set(m[1], file)
  }

  it('finds the controls', () => {
    expect(found.size).toBeGreaterThan(80)
  })

  it('every path resolves in the AppSettings schema', () => {
    const bad = [...found].filter(([p]) => !resolveField(p)).map(([p, f]) => `${p} (${f.replace(ROOT, '')})`)
    expect(bad).toEqual([])
  })
})
