import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'
import { describe, expect, it } from 'vitest'

// Colour literals (hex, rgb(), hsl(), ...) are only allowed in tokens.css and data-colors.ts.
// Everything else must use var(--token) or import from data-colors.
const SRC = join(__dirname, '..')
const ALLOWED = new Set(['ds/tokens.css', 'ds/data-colors.ts'])
const SKIP_DIRS = new Set(['api', 'node_modules'])
const LITERAL = /#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|hwb|oklch|oklab|lab|lch)\(/

function walk(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name)
    if (statSync(p).isDirectory()) {
      if (!SKIP_DIRS.has(name)) walk(p, out)
    } else if (/\.(css|ts|tsx)$/.test(name) && !/\.test\.tsx?$/.test(name)) out.push(p)
  }
  return out
}

describe('colour literal guard', () => {
  it('has no colour literals outside tokens.css and data-colors.ts', () => {
    const offenders: string[] = []
    for (const file of walk(SRC)) {
      const rel = relative(SRC, file)
      if (ALLOWED.has(rel)) continue
      readFileSync(file, 'utf8')
        .split('\n')
        .forEach((line, i) => {
          if (LITERAL.test(line)) offenders.push(`${rel}:${i + 1}: ${line.trim()}`)
        })
    }
    expect(offenders).toEqual([])
  })

  it('detects literals (self-check)', () => {
    expect(LITERAL.test('color: #fff;')).toBe(true)
    expect(LITERAL.test('background: rgb(0 0 0 / 0.4)')).toBe(true)
    expect(LITERAL.test('color: var(--text)')).toBe(false)
    expect(LITERAL.test('href="#feedback"')).toBe(false)
  })
})
