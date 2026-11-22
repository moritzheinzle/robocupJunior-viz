import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { ChevronLeft, ChevronRight, Database } from 'lucide-react'
import { useEffect, useMemo } from 'react'
import { Link, useSearch } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { useUi } from '../../../app/uiStore'
import { Button, ConfirmDialog, Dialog, EmptyState, KeyHint, Spinner, toast } from '../../../ds'
import { queryClient } from '../../../api/queryClient'
import { datasetsQuery, useDatasets } from '../api'
import { deletePositions } from './actions'
import { atlasCache, rowsCache } from './caches'
import { Grid } from './Grid'
import { classOrder } from './keymap'
import { ExploreInspector, sampleImageUrl, useSampleRow } from './Inspector'
import { classesKey, useExplore } from './store'
import { Toolbar } from './Toolbar'
import { useExploreCommands, useExploreHotkeys } from './useExploreKeys'
import { ZoomImage } from './ZoomImage'
import s from './Explore.module.css'

/** Large view of one sample; Left/Right step through the filtered list. */
function LargeView() {
  const pos = useExplore((x) => x.detail)
  const total = useExplore((x) => x.total)
  const dataset = useExplore((x) => x.dataset)
  const info = useExplore((x) => x.info)
  const classes = useExplore((x) => x.classes)
  const q = useExplore((x) => x.q)
  const scope = useMemo(() => (dataset && info ? { name: dataset, rev: info.rev, classes: classesKey(classes), q } : null), [dataset, info, classes, q])
  const row = useSampleRow(scope, pos)
  const step = (d: number) => {
    const st = useExplore.getState()
    if (pos == null) return
    const n = Math.max(0, Math.min(total - 1, pos + d))
    st.setDetail(n)
    st.setSel({ set: new Set([n]), anchor: n, focus: n })
  }
  useEffect(() => {
    if (pos == null) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'ArrowLeft') step(-1)
      else if (e.key === 'ArrowRight') step(1)
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pos, total])
  return (
    <Dialog
      open={pos != null}
      onOpenChange={(o) => !o && useExplore.getState().setDetail(null)}
      title={row ? `${row.label} · sample ${row.id}` : 'Sample'}
      width={720}
      footer={
        <>
          <span className={s.largeHint}>
            <KeyHint keys="←" /> <KeyHint keys="→" /> step · <KeyHint keys="Esc" /> close · Ctrl+wheel zooms
          </span>
          <Button size="sm" icon={<ChevronLeft />} aria-label="Previous sample" onClick={() => step(-1)} disabled={pos === 0} />
          <Button size="sm" icon={<ChevronRight />} aria-label="Next sample" onClick={() => step(1)} disabled={pos != null && pos >= total - 1} />
        </>
      }
    >
      {scope && row && <ZoomImage key={row.id} className={s.largeZoom} src={sampleImageUrl(scope.name, row.id, scope.rev)} alt={`Sample ${row.id}`} testId="explore-large" />}
    </Dialog>
  )
}

function useFilteredTotal(): void {
  const dataset = useExplore((x) => x.dataset)
  const info = useExplore((x) => x.info)
  const classes = useExplore((x) => x.classes)
  const q = useExplore((x) => x.q)
  const ck = classesKey(classes)
  const rev = info?.rev
  const local = info ? (classes.length ? classes.reduce((n, c) => n + (info.classes[c] ?? 0), 0) : info.count) : 0
  const remote = useQuery({
    queryKey: ['datasets-total', dataset, rev, ck, q],
    enabled: !!dataset && !!rev && q !== '',
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    queryFn: async () => {
      const p = new URLSearchParams({ limit: '1' })
      if (ck) p.set('class', ck)
      p.set('q', q)
      const res = await fetch(`/api/datasets/${encodeURIComponent(dataset!)}/samples?${p}`)
      return ((await res.json()) as { total: number }).total
    },
  })
  const total = q === '' ? local : (remote.data ?? 0)
  useEffect(() => useExplore.getState().setTotal(total), [total])
}

/** Keep the store's dataset/info in step with the URL and the dataset list. */
function useDatasetWiring(datasets: ReturnType<typeof useDatasets>['data']): void {
  const search = useSearch()
  const param = new URLSearchParams(search).get('dataset')
  const dataset = useExplore((x) => x.dataset)

  useEffect(() => {
    if (param && param !== useExplore.getState().dataset) useExplore.getState().setDataset(param)
  }, [param])

  useEffect(() => {
    if (!datasets) return
    const st = useExplore.getState()
    const cur = datasets.find((d) => d.name === st.dataset)
    if (!cur) {
      const next = [...datasets].sort((a, b) => b.modified - a.modified)[0]
      if (st.info) st.setInfo(null)
      if (next && !param) st.setDataset(next.name)
      else if (!next && st.dataset) st.setDataset(null)
      return
    }
    const prev = st.info
    if (prev === cur) return
    if (prev && prev.name === cur.name && prev.rev !== cur.rev && cur.rev !== st.ownRev) {
      // changed by something else (a generation finished, another tab): positions are no longer valid
      st.setSel({ set: new Set(), anchor: null, focus: null })
      toast.message(`"${cur.name}" was updated`)
    }
    st.setInfo(cur)
  }, [datasets, dataset, param])

  useEffect(() => {
    const stale = () => void queryClient.invalidateQueries({ queryKey: datasetsQuery.queryKey })
    atlasCache.onStale = stale
    rowsCache.onStale = stale
    return () => {
      atlasCache.onStale = null
      rowsCache.onStale = null
    }
  }, [])
}

export function Explore() {
  const { data: datasets, isLoading } = useDatasets()
  useDatasetWiring(datasets)
  useFilteredTotal()
  useExploreHotkeys()
  const info = useExplore((x) => x.info)
  const total = useExplore((x) => x.total)
  const confirm = useExplore((x) => x.confirmDelete)
  const rightPanel = useUi((u) => u.rightPanel)
  useExploreCommands(info ? classOrder(info.classes).join('\u0000') : '')

  const pick = (name: string) => {
    useExplore.getState().setDataset(name)
    navigate(`/data/explore?dataset=${encodeURIComponent(name)}`, { replace: true })
  }

  if (isLoading) return <div className={s.center}><Spinner /></div>
  if (!datasets || datasets.length === 0) {
    return (
      <EmptyState
        icon={<Database />}
        title="No datasets yet"
        description="Generate a dataset first, then browse, filter, relabel and clean it here."
        action={
          <Link href="/data/generate">
            <Button variant="primary">Go to Generate</Button>
          </Link>
        }
      />
    )
  }

  return (
    <div className={s.explore} data-testid="explore-tab" data-dataset={info?.name} data-rev={info?.rev}>
      <div className={s.main}>
        <Toolbar datasets={datasets} onPickDataset={pick} />
        <div className={s.gridBox}>
          {info && total > 0 ? (
            <Grid onOpen={(p) => useExplore.getState().setDetail(p)} />
          ) : (
            <EmptyState title={info ? 'No samples match' : 'Choose a dataset'} description={info ? 'Change the class filter or the search text.' : undefined} />
          )}
        </div>
      </div>
      {rightPanel && <ExploreInspector />}
      <LargeView />
      <ConfirmDialog
        open={confirm != null}
        onOpenChange={(o) => !o && useExplore.getState().setConfirmDelete(null)}
        title={`Delete ${confirm?.length.toLocaleString() ?? 0} samples?`}
        description="The images are removed from the dataset on disk. This cannot be undone."
        confirmLabel="Delete"
        destructive
        onConfirm={() => confirm && void deletePositions(confirm)}
      />
    </div>
  )
}
