import { useMemo, useState } from 'react'
import { Button, EmptyState, Segmented, Select, Spinner } from '../../ds'
import { useRunMetricRows } from './api'
import { buildCharts, defaultEvent, eventCounts, RUN_STYLES } from './metrics'
import { PlotChart } from './PlotChart'
import s from './Runs.module.css'

const CAP = 12

/** Metric charts of one run by event. Live for a running run (backlog plus topic pushes). */
export function RunMetrics({ runId, running, events }: { runId: string; running: boolean; events: Record<string, number> }) {
  const { rows, loading } = useRunMetricRows(runId, running)
  const counts = useMemo(() => (rows.length ? eventCounts(rows) : events), [rows, events])
  const names = Object.keys(counts).sort()
  const [picked, setPicked] = useState('')
  const event = picked && counts[picked] ? picked : defaultEvent(counts)
  const [showAll, setShowAll] = useState(false)
  const built = useMemo(() => buildCharts(rows, event), [rows, event])

  if (loading && !rows.length) return <Spinner size={16} label="Loading metrics" />
  if (!names.length) return <EmptyState title={running ? 'Waiting for the first metric' : 'No metrics recorded'} description="Charts appear as soon as the run writes metric rows." />
  const charts = showAll ? built.charts : built.charts.slice(0, CAP)
  return (
    <div data-testid="run-metrics" data-event={event} data-live={running ? '1' : '0'}>
      <div className={s.metricBar}>
        {names.length <= 4 ? (
          <Segmented size="sm" aria-label="Metric event" value={event} onChange={setPicked} options={names.map((n) => ({ value: n, label: `${n} (${counts[n]})` }))} />
        ) : (
          <Select size="sm" aria-label="Metric event" value={event} onChange={setPicked} options={names.map((n) => ({ value: n, label: `${n} (${counts[n]})` }))} />
        )}
        <span className={s.dim}>x: {built.xKey}</span>
        {built.decimated && <span className={s.note} data-testid="decimated-note">Charts show a reduced set of points (peaks kept)</span>}
      </div>
      {built.charts.length === 0 ? (
        <p className={s.dim}>The event "{event}" has no numeric values to plot.</p>
      ) : (
        <div className={s.charts}>
          {charts.map((c) => (
            <PlotChart
              key={c.id}
              testId={`chart-${c.id}`}
              title={c.title}
              xLabel={built.xKey}
              data={c.data}
              series={c.labels.map((label, i) => ({ label, style: RUN_STYLES[i % RUN_STYLES.length] }))}
              note={c.data[0].length < c.total ? `${c.data[0].length} of ${c.total} points` : undefined}
            />
          ))}
        </div>
      )}
      {!showAll && built.charts.length > CAP && (
        <Button size="sm" onClick={() => setShowAll(true)}>
          Show all {built.charts.length} charts
        </Button>
      )}
    </div>
  )
}
