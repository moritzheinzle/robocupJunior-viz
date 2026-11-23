// Keeps only the OpenAPI schemas that `lib/useSchemaField.ts` can reach, so the runtime bundle does not carry the whole spec.
import { readFileSync, writeFileSync } from 'node:fs'

export const ROOTS = ['AppSettings', 'GeneratorParams', 'EvolveConfigDto', 'BenchmarkRequest']

export function slice(schemas) {
  const keep = {}
  const visit = (node) => {
    if (Array.isArray(node)) return node.forEach(visit)
    if (!node || typeof node !== 'object') return
    for (const [k, v] of Object.entries(node)) {
      if (k === '$ref' && typeof v === 'string') {
        const name = v.split('/').pop()
        if (!(name in keep)) {
          keep[name] = schemas[name]
          visit(schemas[name])
        }
      } else visit(v)
    }
  }
  for (const r of ROOTS) {
    keep[r] = schemas[r]
    visit(schemas[r])
  }
  return keep
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const spec = JSON.parse(readFileSync('src/api/openapi.json', 'utf8'))
  writeFileSync('src/api/settingsSchema.json', JSON.stringify({ schemas: slice(spec.components.schemas) }) + '\n')
}
