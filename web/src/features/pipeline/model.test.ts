import { describe, expect, it } from 'vitest'
import type { RunItem } from '../runs/model'
import { describeStep, descendsFrom, nextAction, pipelineStates, stepForPath, type StepId } from './model'

let t = 0
const run = (id: string, kind: string, over: Partial<RunItem> = {}): RunItem => ({ id, kind, name: id, status: 'succeeded', created: ++t, ended: null, tags: [], parents: [], summary: {}, ...over })
const st = (runs: RunItem[]) => Object.fromEntries(pipelineStates(runs).map((s) => [s.id, s.status])) as Record<StepId, string | null>

describe('pipelineStates', () => {
  it('has no runs: sim has no status, the rest are none', () => {
    expect(st([])).toEqual({ sim: null, data: 'none', train: 'none', eval: 'none', deploy: 'none' })
  })
  it('a clean chain is fresh', () => {
    const d = run('d', 'dataset')
    const tr = run('tr', 'train', { parents: ['d'] })
    const ev = run('ev', 'eval-model', { parents: ['d', 'tr'] })
    expect(st([ev, tr, d])).toEqual({ sim: null, data: 'fresh', train: 'fresh', eval: 'fresh', deploy: 'none' })
  })
  it('a newer dataset makes train stale, and a newer train makes eval and deploy stale', () => {
    const d = run('d', 'dataset')
    const tr = run('tr', 'train', { parents: ['d'] })
    const dep = run('dep', 'deploy', { parents: ['tr'] })
    const d2 = run('d2', 'dataset')
    expect(st([d, tr, dep, d2])).toMatchObject({ data: 'fresh', train: 'stale', deploy: 'fresh' })
    const tr2 = run('tr2', 'train', { parents: ['d2'] })
    expect(st([d, tr, dep, d2, tr2])).toMatchObject({ train: 'fresh', deploy: 'stale' })
  })
  it('descent is transitive', () => {
    const d = run('d', 'dataset')
    const tr = run('tr', 'train', { parents: ['d'] })
    const mid = run('mid', 'other', { parents: ['tr'] })
    const ev = run('ev', 'eval-model', { parents: ['mid'] })
    expect(st([d, tr, mid, ev]).eval).toBe('fresh')
  })
  it('a missing parent counts as not descending (stale), but only when an upstream success exists', () => {
    const tr = run('tr', 'train', { parents: ['gone'] })
    expect(st([tr]).train).toBe('fresh') // no dataset run at all: nothing to compare with
    expect(st([run('d', 'dataset'), { ...tr, created: 99 }]).train).toBe('stale')
  })
  it('cancelled runs are ignored, even as the newest', () => {
    const d = run('d', 'dataset')
    const tr = run('tr', 'train', { parents: ['d'] })
    const d2 = run('d2', 'dataset', { status: 'cancelled' })
    expect(st([d, tr, d2])).toMatchObject({ data: 'fresh', train: 'fresh' })
    expect(st([run('c', 'train', { status: 'cancelled' })]).train).toBe('none')
  })
  it('running wins, even over a stale or failed history', () => {
    const d = run('d', 'dataset')
    const tr = run('tr', 'train', { parents: ['d'] })
    expect(st([d, tr, run('tr2', 'train', { status: 'running' })]).train).toBe('running')
    expect(st([d, run('f', 'train', { status: 'failed' }), run('r', 'train', { status: 'running' })]).train).toBe('running')
  })
  it('failed shows while the newest finished run failed, and a later success clears it', () => {
    const d = run('d', 'dataset')
    const ok = run('ok', 'train', { parents: ['d'] })
    const bad = run('bad', 'train', { status: 'failed' })
    expect(st([d, ok, bad]).train).toBe('failed')
    const ok2 = run('ok2', 'train', { parents: ['d'] })
    expect(st([d, ok, bad, ok2]).train).toBe('fresh')
    expect(st([bad]).train).toBe('failed')
  })
  it('a cancelled run after a failure does not hide the failure', () => {
    const bad = run('bad', 'train', { status: 'failed' })
    expect(st([bad, run('c', 'train', { status: 'cancelled' })]).train).toBe('failed')
  })
  it('mixed history: the newest success decides, older ones do not', () => {
    const d1 = run('d1', 'dataset')
    const old = run('old', 'train', { parents: ['d1'] })
    const d2 = run('d2', 'dataset')
    const cur = run('cur', 'train', { parents: ['d2'] })
    expect(st([d1, old, d2, cur]).train).toBe('fresh')
    expect(st([cur, old, d1, d2]).train).toBe('fresh') // input order does not matter
  })
  it('ignores the maze eval kind and unknown kinds; reflects a deploy run', () => {
    const tr = run('tr', 'train')
    expect(st([run('e', 'eval'), run('x', 'evolve')]).eval).toBe('none')
    expect(st([tr, run('dep', 'deploy', { parents: ['tr'] })]).deploy).toBe('fresh')
  })
  it('survives a parent cycle', () => {
    const a = run('a', 'train', { parents: ['b'] })
    const b = run('b', 'dataset', { parents: ['a'] })
    expect(descendsFrom(a, 'zzz', new Map([a, b].map((r) => [r.id, r])))).toBe(false)
    expect(st([a, b]).train).toBe('fresh')
  })
})

describe('nextAction', () => {
  const states = (runs: RunItem[]) => pipelineStates(runs)
  it('sim points to data until data exists', () => {
    expect(nextAction('sim', states([]))?.label).toBe('Next: Data')
    expect(nextAction('sim', states([run('d', 'dataset')]))).toBeNull()
  })
  it('shows only once the current step has a result', () => {
    expect(nextAction('data', states([]))).toBeNull()
    expect(nextAction('data', states([run('d', 'dataset')]))?.step.id).toBe('train')
    expect(nextAction('data', states([run('d', 'dataset'), run('r', 'dataset', { status: 'running' })]))).toBeNull()
  })
  it('asks to update a stale next step and not when it is fresh', () => {
    const d = run('d', 'dataset')
    const tr = run('tr', 'train', { parents: ['d'] })
    expect(nextAction('data', states([d, tr]))).toBeNull()
    expect(nextAction('data', states([d, tr, run('d2', 'dataset')]))?.label).toBe('Update: Train')
  })
  it('deploy is last', () => {
    expect(nextAction('deploy', states([run('dep', 'deploy')]))).toBeNull()
    expect(nextAction('eval', states([run('d', 'dataset'), run('t', 'train'), run('e', 'eval-model')]))?.step.id).toBe('deploy')
  })
})

describe('helpers', () => {
  it('maps paths to steps', () => {
    expect(stepForPath('/train/tester')?.id).toBe('eval')
    expect(stepForPath('/train/train')?.id).toBe('train')
    expect(stepForPath('/runs')).toBeNull()
    expect(stepForPath('/robot')?.id).toBe('deploy')
  })
  it('says honestly that deploy has no runs', () => {
    const [, , , , dep] = pipelineStates([])
    expect(describeStep({ id: 'deploy', label: 'Deploy', path: '/robot', kinds: ['deploy'], upstream: 'train' }, dep)).toMatch(/no deploy runs yet/)
  })
  it('does not claim "no runs" or suggest a step before runs have loaded', () => {
    const def = { id: 'train', label: 'Train', path: '/train', kinds: ['train'], upstream: 'data' } as const
    expect(describeStep({ ...def, kinds: ['train'] }, undefined)).toBe('Train: status unavailable')
    expect(nextAction('sim', [])).toBeNull()
    expect(nextAction('data', [])).toBeNull()
  })
})
