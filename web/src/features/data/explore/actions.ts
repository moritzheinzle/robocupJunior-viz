import { api } from '../../../api/client'
import { queryClient } from '../../../api/queryClient'
import { toast } from '../../../ds'
import { datasetsQuery } from '../api'
import type { DatasetInfo } from '../model'
import { rowsCache, rowsUrl, type Scope } from './caches'
import { ATLAS_PAGE, pageOf } from './gridMath'
import { DELETE_CONFIRM_ABOVE } from './keymap'
import { emptySelection, selectedList } from './selection'
import { classesKey, useExplore } from './store'

const st = () => useExplore.getState()

export function currentScope(): Scope | null {
  const { dataset, info, classes, q } = st()
  if (!dataset || !info) return null
  return { name: dataset, rev: info.rev, classes: classesKey(classes), q }
}

/** Rows of one page of the filtered list (cached). */
export function ensureRows(scope: Scope, page: number) {
  return rowsCache.load(scope, page, rowsUrl(scope, page))
}

/** Sample ids and current labels for filtered positions (fetches the metadata pages that are missing). */
export async function resolve(scope: Scope, positions: readonly number[]): Promise<{ ids: number[]; labels: string[] }> {
  const pages = [...new Set(positions.map((p) => pageOf(p)))]
  const rows = new Map<number, Awaited<ReturnType<typeof ensureRows>>>()
  for (let i = 0; i < pages.length; i += 4) {
    await Promise.all(pages.slice(i, i + 4).map(async (p) => rows.set(p, await ensureRows(scope, p))))
  }
  const ids: number[] = []
  const labels: string[] = []
  for (const pos of positions) {
    const r = rows.get(pageOf(pos))?.[pos % ATLAS_PAGE]
    if (r) {
      ids.push(r.id)
      labels.push(r.label)
    }
  }
  return { ids, labels }
}

/** Store a mutation result: the dataset list cache, the open dataset's info and the "our own rev" marker. */
function applyInfo(info: DatasetInfo): void {
  queryClient.setQueryData<DatasetInfo[]>(datasetsQuery.queryKey, (list) => list?.map((d) => (d.name === info.name ? info : d)))
  const s = st()
  if (s.dataset === info.name) {
    s.setOwnRev(info.rev)
    s.setInfo(info)
  }
}

function detail(error: unknown): string {
  const d = (error as { detail?: unknown } | undefined)?.detail
  return typeof d === 'string' ? d : ''
}

/** 409 or another failure: reload the dataset and tell the user. */
function failed(status: number, error: unknown, what: string): void {
  void queryClient.invalidateQueries({ queryKey: datasetsQuery.queryKey })
  st().setSel(emptySelection)
  if (status === 409) toast.error('The dataset changed elsewhere. Reloaded; select again and retry.')
  else toast.error(detail(error) || `${what} failed`)
}

/** Relabel by sample id. Returns the new dataset info, or null (the error is already toasted). */
async function postRelabel(name: string, ids: number[], label: string, rev: string): Promise<DatasetInfo | null> {
  const { data, error, response } = await api.POST('/api/datasets/{name}/relabel', { params: { path: { name } }, body: { ids, label, rev } })
  if (!data) {
    failed(response.status, error, 'Relabel')
    return null
  }
  applyInfo(data.dataset)
  return data.dataset
}

/** Relabel the samples at `positions` of the current filter; offers Undo (re-relabel to the previous labels). */
export async function relabelPositions(positions: readonly number[], label: string): Promise<void> {
  const scope = currentScope()
  if (!scope || positions.length === 0 || st().busy) return
  st().setBusy(true)
  try {
    const { ids, labels } = await resolve(scope, positions)
    const moving = ids.map((id, i) => ({ id, from: labels[i] })).filter((x) => x.from !== label)
    if (moving.length === 0) return void toast.message(`Already "${label}"`)
    const info = await postRelabel(scope.name, moving.map((m) => m.id), label, scope.rev)
    if (!info) return
    // Positions are stable under a relabel unless a class filter is active (the samples leave the filter).
    if (st().classes.length > 0) st().setSel(emptySelection)
    const from = new Map<string, number[]>()
    for (const m of moving) from.set(m.from, [...(from.get(m.from) ?? []), m.id])
    toast.success(`Relabeled ${moving.length} to ${label}`, {
      action: { label: 'Undo', onClick: () => void undoRelabel(scope.name, from) },
    })
  } finally {
    st().setBusy(false)
  }
}

async function undoRelabel(name: string, from: Map<string, number[]>): Promise<void> {
  if (st().busy) return
  st().setBusy(true)
  try {
    for (const [label, ids] of from) {
      const rev = st().dataset === name ? st().info?.rev : undefined
      if (!rev) return void toast.error('Cannot undo: the dataset is not open anymore.')
      const info = await postRelabel(name, ids, label, rev)
      if (!info) return
    }
    toast.message('Relabel undone')
  } finally {
    st().setBusy(false)
  }
}

export async function deletePositions(positions: readonly number[]): Promise<void> {
  const scope = currentScope()
  if (!scope || positions.length === 0 || st().busy) return
  st().setBusy(true)
  try {
    const { ids } = await resolve(scope, positions)
    const { data, error, response } = await api.POST('/api/datasets/{name}/delete', {
      params: { path: { name: scope.name } },
      body: { ids, rev: scope.rev },
    })
    if (!data) return failed(response.status, error, 'Delete')
    applyInfo(data.dataset)
    st().setSel(emptySelection)
    st().setDetail(null)
    toast.success(`Deleted ${data.changed} sample${data.changed === 1 ? '' : 's'}`)
  } finally {
    st().setBusy(false)
  }
}

export function relabelSelection(label: string): void {
  void relabelPositions(selectedList(st().sel), label)
}

/** Delete the selection: immediately up to DELETE_CONFIRM_ABOVE samples (a toast reports it), a confirm dialog above. */
export function deleteSelection(): void {
  const pos = selectedList(st().sel)
  if (pos.length === 0) return
  if (pos.length > DELETE_CONFIRM_ABOVE) st().setConfirmDelete(pos)
  else void deletePositions(pos)
}
