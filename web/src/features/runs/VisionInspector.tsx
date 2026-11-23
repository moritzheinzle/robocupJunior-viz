import { useQuery } from '@tanstack/react-query'
import { Download, RefreshCw } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'wouter'
import { api } from '../../api/client'
import type { components } from '../../api/schema'
import { Button, cx, EmptyState, toast, useTheme, victimTypes } from '../../ds'
import s from './VisionInspector.module.css'

type VisionEventInfo = components['schemas']['VisionEventInfo']
type FilterKind = 'all' | 'fp' | 'miss' | 'low_conf' | 'tp' | 'keyframe'

const FILTERS: { id: FilterKind; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'fp', label: 'False Positive' },
  { id: 'miss', label: 'Missed Victim' },
  { id: 'low_conf', label: 'Low Conf' },
  { id: 'tp', label: 'True Positive' },
  { id: 'keyframe', label: 'Keyframe' },
]

export function VisionInspector({ runId, live = false }: { runId?: string; live?: boolean }) {
  const theme = useTheme()
  const pal = victimTypes[theme]
  const [filter, setFilter] = useState<FilterKind>('all')
  const [selIdx, setSelIdx] = useState(0)
  const [checked, setChecked] = useState<Record<string, boolean>>({})
  const [labels, setLabels] = useState<Record<string, string>>({})
  const [datasetName, setDatasetName] = useState('hard_examples')
  const [exporting, setExporting] = useState(false)
  const [exportedDir, setExportedDir] = useState<string | null>(null)

  const { data, refetch, isFetching } = useQuery({
    queryKey: runId ? ['runs', runId, 'vision-events'] : ['arena', 'vision-events'],
    refetchInterval: live ? 1500 : false,
    queryFn: async () => {
      if (runId) {
        const res = await api.GET('/api/runs/{run_id}/vision-events', { params: { path: { run_id: runId } } })
        return res.data ?? { recording: false, run_id: runId, events: [] }
      }
      const res = await api.GET('/api/arena/vision-events')
      return res.data ?? { recording: false, run_id: null, events: [] }
    },
  })

  const allEvents: VisionEventInfo[] = data?.events ?? []
  const filtered = useMemo(
    () => (filter === 'all' ? allEvents : allEvents.filter((e) => e.kind === filter)),
    [allEvents, filter],
  )
  const cur = filtered[Math.min(selIdx, Math.max(0, filtered.length - 1))]

  useEffect(() => {
    setSelIdx(0)
  }, [filter])

  if (!allEvents.length) {
    return (
      <EmptyState
        title="No vision events captured yet"
        description={
          live
            ? 'Drive or run Auto-explore near victims to capture false positives, missed victims, and low-confidence ROIs.'
            : 'Enable Record in Arena before driving to persist vision events into a run.'
        }
      />
    )
  }

  const selectedIds = Object.entries(checked)
    .filter(([, on]) => on)
    .map(([id]) => id)

  const selectHardExamples = () => {
    const next: Record<string, boolean> = {}
    for (const e of allEvents) {
      if (e.kind === 'fp' || e.kind === 'miss' || e.kind === 'low_conf') next[e.id] = true
    }
    setChecked(next)
  }

  const handleExport = async () => {
    const ids = selectedIds.length ? selectedIds : cur ? [cur.id] : []
    if (!ids.length) return
    setExporting(true)
    const items = ids.map((id) => {
      const ev = allEvents.find((e) => e.id === id)
      return {
        id,
        label: labels[id] ?? ev?.suggested_label ?? 'negative',
        run_id: runId ?? null,
      }
    })
    const res = await api.POST('/api/arena/vision-events/export', {
      body: { dataset_name: datasetName.trim() || 'hard_examples', target_size: 32, items },
    })
    setExporting(false)
    if (res.data) {
      setExportedDir(res.data.dataset_dir)
      toast(`Exported ${res.data.exported} crop(s) to ${res.data.dataset_dir}`)
    } else {
      toast('Export failed')
    }
  }

  return (
    <div className={s.wrap} data-testid="vision-inspector">
      <div className={s.filters}>
        {FILTERS.map((f) => {
          const count = f.id === 'all' ? allEvents.length : allEvents.filter((e) => e.kind === f.id).length
          return (
            <button
              key={f.id}
              type="button"
              className={cx(s.chip, filter === f.id && s.chipActive)}
              onClick={() => setFilter(f.id)}
            >
              {f.label} ({count})
            </button>
          )
        })}
        <Button size="sm" variant="ghost" icon={<RefreshCw size={12} />} onClick={() => void refetch()} disabled={isFetching}>
          Refresh
        </Button>
        <Button size="sm" variant="ghost" onClick={selectHardExamples}>
          Select FP + Miss
        </Button>
      </div>

      {cur && (
        <div className={s.grid}>
          <div className={s.viewer}>
            <div className={s.frameBox}>
              <img className={s.frameImg} src={cur.image_url} alt={`${cur.cam} ${cur.kind}`} />
              <svg className={s.overlaySvg} viewBox="0 0 640 480" preserveAspectRatio="xMidYMid meet">
                {(cur.boxes ?? []).map((b, i) => (
                  <rect
                    key={`b-${i}`}
                    x={b.x0}
                    y={b.y0}
                    width={Math.max(1, b.x1 - b.x0)}
                    height={Math.max(1, b.y1 - b.y0)}
                    fill="none"
                    stroke={cur.kind === 'fp' ? pal.fake : pal.happy}
                    strokeWidth={3}
                  />
                ))}
                {cur.gt_box && (
                  <rect
                    x={cur.gt_box.x0}
                    y={cur.gt_box.y0}
                    width={Math.max(1, cur.gt_box.x1 - cur.gt_box.x0)}
                    height={Math.max(1, cur.gt_box.y1 - cur.gt_box.y0)}
                    fill="none"
                    stroke={pal.neutral}
                    strokeWidth={3}
                    strokeDasharray="6 4"
                  />
                )}
              </svg>
            </div>
            {filtered.length > 1 && (
              <input
                type="range"
                className={s.scrubber}
                min={0}
                max={filtered.length - 1}
                value={Math.min(selIdx, filtered.length - 1)}
                onChange={(e) => setSelIdx(Number(e.target.value))}
                aria-label="Vision event timeline"
              />
            )}
            <div className={s.meta}>
              <span>Cam: {cur.cam}</span>
              <span>Kind: {cur.kind}</span>
              {cur.label && <span>Pred: {cur.label} ({Math.round(cur.conf * 100)}%)</span>}
              {cur.gt_label && <span>GT: {cur.gt_label}</span>}
              {cur.miss_reason && <span>Cause: {cur.miss_reason === 'roi_miss' ? 'ROI miss' : 'CNN rejected'}</span>}
              <span>Pose: ({cur.pose.x.toFixed(2)}, {cur.pose.z.toFixed(2)}) {cur.pose.yaw_deg.toFixed(0)}°</span>
            </div>
          </div>

          <div className={s.list}>
            {filtered.map((e, i) => (
              <div
                key={e.id}
                className={cx(s.row, cur.id === e.id && s.rowActive)}
                onClick={() => setSelIdx(i)}
              >
                <input
                  type="checkbox"
                  checked={!!checked[e.id]}
                  onChange={(ev) => setChecked((p) => ({ ...p, [e.id]: ev.target.checked }))}
                  onClick={(ev) => ev.stopPropagation()}
                  aria-label={`Select ${e.id}`}
                />
                <div className={s.rowMain}>
                  <div className={s.rowTop}>
                    <span className={s.kindTag}>{e.kind}</span>
                    <span>{e.cam}</span>
                    <span>{e.label || e.gt_label || '–'}</span>
                    {e.miss_reason && <span>({e.miss_reason === 'roi_miss' ? 'ROI' : 'CNN'})</span>}
                  </div>
                </div>
                <input
                  className={s.labelInput}
                  value={labels[e.id] ?? e.suggested_label}
                  onChange={(ev) => setLabels((p) => ({ ...p, [e.id]: ev.target.value }))}
                  onClick={(ev) => ev.stopPropagation()}
                  aria-label={`Label for ${e.id}`}
                />
              </div>
            ))}
          </div>
        </div>
      )}

      <div className={s.exportBar}>
        <input
          className={s.dsInput}
          value={datasetName}
          onChange={(e) => setDatasetName(e.target.value)}
          placeholder="Dataset name (e.g. hard_examples)"
          aria-label="Target dataset name"
        />
        <Button size="sm" variant="primary" icon={<Download size={13} />} disabled={exporting} onClick={() => void handleExport()}>
          Export {selectedIds.length || (cur ? 1 : 0)} to Dataset
        </Button>
        {exportedDir && (
          <Link href="/train" className={s.trainLink}>
            Open in Train
          </Link>
        )}
      </div>
    </div>
  )
}
