import { describe, expect, it } from 'vitest'
import { artifactUrl, classifyDelete, compareHref, filtersToSearch, flatten, formatApiError, mergePages, parseCompare, parseFilters, previewKind, splitNew, summaryDigest, toggleSelected, pageQuery, type RunItem, type RunPage } from './model'

const run = (id: string, created: number): RunItem => ({ id, kind: 'train', name: id, status: 'succeeded', created, ended: null, tags: [], parents: [], summary: {} })
const page = (items: RunItem[], next: string | null = null): RunPage => ({ items, total: 9, next_cursor: next })

describe('filters in the URL', () => {
  it('round-trips and drops empty fields and unknown statuses', () => {
    const f = parseFilters('?kind=train&status=failed&tag=a%20b&q=hello')
    expect(f).toEqual({ kind: 'train', status: 'failed', tag: 'a b', q: 'hello' })
    expect(parseFilters(filtersToSearch(f))).toEqual(f)
    expect(filtersToSearch({ kind: '', status: '', tag: '', q: '' })).toBe('')
    expect(parseFilters('?status=bogus').status).toBe('')
  })
  it('builds page query params without empties and trims the text', () => {
    expect(pageQuery({ kind: 'eval', status: '', tag: '', q: ' x ' }, 'c|1', 10)).toEqual({ limit: 10, kind: 'eval', q: 'x', cursor: 'c|1' })
  })
})

describe('paging merge', () => {
  it('dedupes runs that shifted between pages and keeps the server order', () => {
    const merged = mergePages([page([run('d', 4), run('c', 3)], 'x'), page([run('c', 3), run('b', 2)]), page([run('a', 1)])])
    expect(merged.map((r) => r.id)).toEqual(['d', 'c', 'b', 'a'])
  })
  it('breaks created ties by id descending', () => {
    expect(mergePages([page([run('a', 5), run('b', 5)])]).map((r) => r.id)).toEqual(['b', 'a'])
  })
  it('holds back runs newer than the anchor while scrolled', () => {
    const items = [run('e', 5), run('d', 4), run('c', 3)]
    expect(splitNew(items, { created: 4, id: 'd' })).toEqual({ shown: items.slice(1), fresh: 1 })
    expect(splitNew(items, null).fresh).toBe(0)
    // the anchor run itself may be deleted: the comparison is by key, not membership
    expect(splitNew([run('e', 5), run('c', 3)], { created: 4, id: 'd' }).fresh).toBe(1)
  })
})

describe('selection and compare URL', () => {
  it('caps the selection at four', () => {
    let sel: string[] = []
    for (const id of ['a', 'b', 'c', 'd']) sel = toggleSelected(sel, id).selected
    expect(toggleSelected(sel, 'e')).toEqual({ selected: sel, rejected: true })
    expect(toggleSelected(sel, 'b').selected).toEqual(['a', 'c', 'd'])
  })
  it('round-trips compare params, dedupes and caps ids', () => {
    const href = compareHref({ ids: ['r1', 'r2'], event: 'epoch', x: 'step', all: true })
    expect(href).toBe('/runs/compare?ids=r1,r2&event=epoch&x=step&diff=all')
    expect(parseCompare(href.split('?')[1])).toEqual({ ids: ['r1', 'r2'], event: 'epoch', x: 'step', all: true })
    expect(parseCompare('?ids=a,a,b,c,d,e').ids).toEqual(['a', 'b', 'c', 'd'])
    expect(parseCompare('').ids).toEqual([])
  })
})

describe('delete flow', () => {
  it('lists dependents on the first 409 and forces on the second', () => {
    const body = { detail: { message: 'has deps', dependents: ['c1', 'c2'] } }
    expect(classifyDelete(409, body, false)).toEqual({ kind: 'dependents', ids: ['c1', 'c2'] })
    expect(classifyDelete(409, body, true).kind).toBe('error')
    expect(classifyDelete(200, {}, true)).toEqual({ kind: 'deleted' })
  })
  it('knows a running run and a run deleted elsewhere', () => {
    expect(classifyDelete(409, { detail: 'run is still running' }, false)).toEqual({ kind: 'running' })
    expect(classifyDelete(404, { detail: 'unknown run' }, false)).toEqual({ kind: 'gone' })
    expect(classifyDelete(500, null, false).kind).toBe('error')
  })
})

describe('API errors', () => {
  it('reads FastAPI 422 lists, strings and message objects', () => {
    expect(formatApiError({ detail: [{ loc: ['body', 'tags'], msg: 'tags must be 1-40 characters on a single line' }] })).toBe('tags: tags must be 1-40 characters on a single line')
    expect(formatApiError({ detail: 'nope' })).toBe('nope')
    expect(formatApiError({ detail: { message: 'm', dependents: [] } })).toBe('m')
    expect(formatApiError(undefined, 'fb')).toBe('fb')
  })
})

describe('artifacts', () => {
  it('previews small json/text/images but never html or svg', () => {
    expect(previewKind({ name: 'a.json', size: 10, media_type: 'application/json' })).toBe('json')
    expect(previewKind({ name: 'a.log', size: 10, media_type: 'text/plain' })).toBe('text')
    expect(previewKind({ name: 'a.png', size: 10, media_type: 'image/png' })).toBe('image')
    expect(previewKind({ name: 'a.json', size: 10_000_000, media_type: 'application/json' })).toBeNull()
    expect(previewKind({ name: 'x.html', size: 10, media_type: 'text/html' })).toBeNull()
    expect(previewKind({ name: 'x.svg', size: 10, media_type: 'image/svg+xml' })).toBeNull()
    expect(previewKind({ name: 'm.onnx', size: 10, media_type: 'application/octet-stream' })).toBeNull()
  })
  it('encodes each path segment', () => {
    expect(artifactUrl('r 1', 'combos/p 1/a#.png')).toBe('/api/runs/r%201/artifacts/combos/p%201/a%23.png')
  })
})

describe('small helpers', () => {
  it('flattens config to dotted paths with lists as leaves', () => {
    expect(flatten({ a: { b: 1, c: [1, 2] }, d: {}, e: 'x' })).toEqual([['a.b', 1], ['a.c', [1, 2]], ['d', {}], ['e', 'x']])
  })
  it('digests scalar summary entries only', () => {
    expect(summaryDigest({ acc: 0.123456, obj: { a: 1 }, name: 'x', n: 3 }, 3)).toEqual([{ key: 'acc', value: '0.1235' }, { key: 'name', value: 'x' }, { key: 'n', value: '3' }])
  })
})
