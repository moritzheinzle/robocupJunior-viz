import { memo, useMemo } from 'react'
import { Segmented, Table, type Column } from '../../../ds'
import { candidateRows, findCandidate, formatMs, type CandidateDto, type ListView } from './model'
import { useEvolve } from './store'
import s from './Evolve.module.css'

/** Table columns; defined once so the table's memoised sorting keeps working across ticks. */
function columns(champion: number | null): Column<CandidateDto>[] {
  return [
    {
      key: 'id',
      header: 'Id',
      cell: (c) => (
        <span>
          {c.id === champion ? '◆ ' : ''}
          {c.id}
        </span>
      ),
      sortValue: (c) => c.id,
      mono: true,
      width: 56,
    },
    { key: 'gen', header: 'G', cell: (c) => c.generation, sortValue: (c) => c.generation, align: 'right', mono: true, width: 48 },
    { key: 'q', header: 'Qual', cell: (c) => c.quality.toFixed(3), sortValue: (c) => c.quality, align: 'right', mono: true },
    { key: 'f1', header: 'F1', cell: (c) => c.metrics.val_f1.toFixed(3), sortValue: (c) => c.metrics.val_f1, align: 'right', mono: true },
    { key: 'iou', header: 'IoU', cell: (c) => c.metrics.mean_iou.toFixed(2), sortValue: (c) => c.metrics.mean_iou, align: 'right', mono: true },
    { key: 'ms', header: 'ms', cell: (c) => formatMs(c.metrics.avg_ms), sortValue: (c) => c.metrics.avg_ms, align: 'right', mono: true },
    { key: 'n', header: 'N', cell: (c) => c.metrics.active_nodes, sortValue: (c) => c.metrics.active_nodes, align: 'right', mono: true, width: 52 },
  ]
}

/**
 * Candidates by stable id. Selection is the pinned id from the store, so a new generation never moves it; if the pinned
 * candidate dropped out of the lists a note says so instead of silently picking another one.
 */
export const Candidates = memo(function Candidates() {
  const view = useEvolve((e) => e.listView)
  const pareto = useEvolve((e) => e.detail?.pareto)
  const population = useEvolve((e) => e.detail?.population)
  const champion = useEvolve((e) => e.detail?.champion ?? null)
  const selected = useEvolve((e) => e.selected)
  const rows = useMemo(
    () => candidateRows({ pareto: pareto ?? [], population: population ?? [] }, view),
    [pareto, population, view],
  )
  const cols = useMemo(() => columns(champion?.id ?? null), [champion?.id])
  const shownId = selected ?? champion?.id ?? null
  const stale = useEvolve((e) => e.selected != null && e.detail != null && findCandidate(e.detail, e.selected) == null)
  return (
    <div className={s.candidates} data-testid="evolve-candidates">
      <div className={s.figTitle}>
        <Segmented<ListView>
          size="sm"
          aria-label="Candidate list"
          value={view}
          onChange={(v) => useEvolve.getState().setListView(v)}
          options={[
            { value: 'pareto', label: `Pareto ${pareto?.length ?? 0}` },
            { value: 'population', label: `Population ${population?.length ?? 0}` },
          ]}
        />
        {selected != null && (
          <button type="button" className={s.linkBtn} onClick={() => useEvolve.getState().select(null)} data-testid="evolve-follow-champion">
            Follow champion
          </button>
        )}
      </div>
      {stale && (
        <p className={s.note} data-testid="evolve-stale">
          #{selected} is no longer in this list (a newer generation replaced it). It stays selected until you pick another.
        </p>
      )}
      <Table
        aria-label="Candidates"
        className={s.candTable}
        rows={rows}
        columns={cols}
        rowKey={(c) => String(c.id)}
        selectedKey={shownId == null ? null : String(shownId)}
        onSelect={(k) => useEvolve.getState().select(Number(k))}
        empty="No candidates yet. They appear after the first generation."
      />
    </div>
  )
})
