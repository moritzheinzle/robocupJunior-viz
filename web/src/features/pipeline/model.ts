import type { RunItem } from '../runs/model'

export type StepId = 'sim' | 'data' | 'train' | 'eval' | 'deploy'
export type StepStatus = 'none' | 'running' | 'failed' | 'fresh' | 'stale'

export interface StepDef {
  id: StepId
  label: string
  /** Where the chip leads. */
  path: string
  /** Run kinds that count for this step. `sim` has none: it is always available and gets no status. */
  kinds: string[]
  /** The step whose newest success this one must descend from. */
  upstream: StepId | null
}

/**
 * Eval means model evaluation (`eval-model`, parents = dataset + train run), not the maze eval of the Arena (`eval`, no lineage).
 * Deploy is judged against train: a deploy ships the model, the eval is only a check on it.
 */
export const STEPS: StepDef[] = [
  { id: 'sim', label: 'Sim', path: '/arena', kinds: [], upstream: null },
  { id: 'data', label: 'Data', path: '/data', kinds: ['dataset'], upstream: null },
  { id: 'train', label: 'Train', path: '/train', kinds: ['train'], upstream: 'data' },
  { id: 'eval', label: 'Eval', path: '/train/tester', kinds: ['eval-model'], upstream: 'train' },
  { id: 'deploy', label: 'Deploy', path: '/robot', kinds: ['deploy'], upstream: 'train' },
]

export interface StepState {
  id: StepId
  /** null for `sim`. */
  status: StepStatus | null
  /** Newest successful run of the step, if any. */
  latest: RunItem | null
}

const newest = (runs: RunItem[]): RunItem | null => runs.reduce<RunItem | null>((a, r) => (!a || r.created > a.created || (r.created === a.created && r.id > a.id) ? r : a), null)

/** True when `run` has `ancestorId` among its transitive parents. Parents that are not in `byId` end that branch; cycles are safe. */
export function descendsFrom(run: RunItem, ancestorId: string, byId: Map<string, RunItem>): boolean {
  const seen = new Set<string>([run.id])
  const stack = [...(run.parents ?? [])]
  while (stack.length) {
    const id = stack.pop() as string
    if (id === ancestorId) return true
    if (seen.has(id)) continue
    seen.add(id)
    stack.push(...(byId.get(id)?.parents ?? []))
  }
  return false
}

/**
 * Pipeline status per step, from runs (any order) and their `parents` lineage.
 *
 * Per step, over its run kinds (cancelled runs are ignored everywhere, as if they never happened):
 *  - running: any run is running.
 *  - failed:  else, the newest finished run failed (a newer success clears it).
 *  - none:    else, no successful run.
 *  - stale:   else, the upstream step has a newest successful run U and the step's newest successful run does not
 *             descend from U (transitively through `parents`; a parent missing from `runs` counts as "does not descend").
 *  - fresh:   else.
 * With no successful upstream run there is nothing to be stale against, so the step is fresh. `sim` has no run kind and no status.
 */
export function pipelineStates(runs: RunItem[]): StepState[] {
  const byId = new Map(runs.map((r) => [r.id, r]))
  const ofStep = (def: StepDef) => runs.filter((r) => def.kinds.includes(r.kind) && r.status !== 'cancelled')
  const latestOk = new Map<StepId, RunItem | null>(STEPS.map((d) => [d.id, newest(ofStep(d).filter((r) => r.status === 'succeeded'))]))
  return STEPS.map((def) => {
    if (def.kinds.length === 0) return { id: def.id, status: null, latest: null }
    const latest = latestOk.get(def.id) ?? null
    const mine = ofStep(def)
    let status: StepStatus
    if (mine.some((r) => r.status === 'running')) status = 'running'
    else if (newest(mine)?.status === 'failed') status = 'failed'
    else if (!latest) status = 'none'
    else {
      const up = def.upstream ? latestOk.get(def.upstream) : null
      status = up && !descendsFrom(latest, up.id, byId) ? 'stale' : 'fresh'
    }
    return { id: def.id, status, latest }
  })
}

/** Step of a URL path: /train/tester is Eval, other /train/* is Train. */
export function stepForPath(path: string): StepDef | null {
  if (path === '/train/tester' || path.startsWith('/train/tester/')) return STEPS.find((s) => s.id === 'eval') ?? null
  const seg = path.split('/')[1]
  return STEPS.find((s) => s.path.split('/')[1] === seg) ?? null
}

export interface NextAction {
  step: StepDef
  label: string
}

/**
 * The quiet "next step" hint for the section the user is in. It shows only once this step has a result
 * (fresh or stale; never while it runs, has failed or is empty) and the following step still needs doing
 * (none, stale or failed). Sim always leads to Data. Deploy is last.
 */
export function nextAction(current: StepId, states: StepState[]): NextAction | null {
  const status = (id: StepId) => states.find((s) => s.id === id)?.status ?? null
  const i = STEPS.findIndex((s) => s.id === current)
  const here = status(current)
  if (current !== 'sim' && here !== 'fresh' && here !== 'stale') return null
  const next = STEPS[i + 1]
  if (!next) return null
  const ns = status(next.id)
  if (ns !== 'none' && ns !== 'stale' && ns !== 'failed') return null
  return { step: next, label: `${ns === 'stale' ? 'Update' : ns === 'failed' ? 'Retry' : 'Next'}: ${next.label}` }
}

export const STATUS_TEXT: Record<StepStatus, string> = { none: 'no runs yet', running: 'running', failed: 'last run failed', fresh: 'up to date', stale: 'out of date' }

/** Tooltip text of a chip. Deploy with no runs says so honestly. */
export function describeStep(def: StepDef, state: StepState | undefined): string {
  if (def.id === 'sim') return 'Sim: always available'
  if (!state?.status) return `${def.label}: status unavailable`
  const st = state.status
  if (def.id === 'deploy' && st === 'none') return 'Deploy: no deploy runs yet (deploy arrives with the Robot screen)'
  const up = def.upstream ? STEPS.find((s) => s.id === def.upstream)?.label : null
  return `${def.label}: ${STATUS_TEXT[st]}${st === 'stale' && up ? ` (not built from the latest ${up} run)` : ''}`
}
