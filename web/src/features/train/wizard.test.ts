import { describe, expect, it } from 'vitest'
import type { JobInfo } from '../jobs/jobs'
import { failureText, parseWizardDetail, stageCounter, wizardPhase, type StageRow } from './wizard'

const job = (over: Partial<JobInfo>): JobInfo => ({ id: 'j', kind: 'train.wizard', title: 't', executor: 'thread', resources: [], state: 'running', created_at: 0, progress: null, progress_text: '', ...over }) as JobInfo
const row = (key: string, state: StageRow['state']): StageRow => ({ key, label: key, state, text: '' })

describe('parseWizardDetail', () => {
  it('reads stages and defaults unknown states to pending', () => {
    const rows = parseWizardDetail({ stage: 'train', stages: [{ key: 'a', label: 'A', state: 'done', text: 'ok' }, { key: 'b', label: 'B', state: 'weird' }] })
    expect(rows).toEqual([
      { key: 'a', label: 'A', state: 'done', text: 'ok' },
      { key: 'b', label: 'B', state: 'pending', text: '' },
    ])
  })
  it('rejects malformed payloads', () => {
    expect(parseWizardDetail(null)).toBeNull()
    expect(parseWizardDetail({})).toBeNull()
    expect(parseWizardDetail({ stages: [{ key: 1, label: 'x' }] })).toBeNull()
  })
})

describe('wizardPhase', () => {
  it('maps job states', () => {
    expect(wizardPhase(null)).toBe('idle')
    expect(wizardPhase(job({ state: 'queued' }))).toBe('running')
    expect(wizardPhase(job({ state: 'failed' }))).toBe('failed')
    expect(wizardPhase(job({ state: 'cancelled' }))).toBe('cancelled')
    expect(wizardPhase(job({ state: 'succeeded' }))).toBe('succeeded')
  })
})

describe('stageCounter', () => {
  it('points at the running stage', () => {
    expect(stageCounter([row('a', 'done'), row('b', 'running'), row('c', 'pending')])).toEqual({ index: 2, total: 3 })
  })
  it('points at the failed stage', () => {
    expect(stageCounter([row('a', 'done'), row('b', 'failed'), row('c', 'pending')])).toEqual({ index: 2, total: 3 })
  })
  it('is the last stage when all are done and null before anything started', () => {
    expect(stageCounter([row('a', 'done'), row('b', 'done')])).toEqual({ index: 2, total: 2 })
    expect(stageCounter([row('a', 'pending')])).toBeNull()
    expect(stageCounter([])).toBeNull()
  })
})

describe('failureText', () => {
  it('strips the exception class and keeps the stage', () => {
    expect(failureText(job({ state: 'failed', error: "StageError: Stage 'train' failed: boom" }))).toBe("Stage 'train' failed: boom")
    expect(failureText(job({ state: 'failed' }))).toBe('The wizard failed')
  })
})
