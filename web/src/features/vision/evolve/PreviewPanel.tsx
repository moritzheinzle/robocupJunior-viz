import { ChevronLeft, ChevronRight, Eye } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Badge, EmptyState, IconButton, Slider, toast } from '../../../ds'
import { StreamCanvas } from '../../stream/StreamCanvas'
import { getPreview, putPreview, useBenchmarkInfo } from './api'
import type { EvolvePreviewMeta } from './model'
import { useEvolve } from './store'
import s from './Evolve.module.css'

/** Sample scrubbing is debounced: dragging the slider sends one request when it settles. */
export const SAMPLE_DEBOUNCE_MS = 120

const asPreviewMeta = (m: unknown): EvolvePreviewMeta | null => {
  const v = m as Partial<EvolvePreviewMeta> | null
  return v && typeof v.cand === 'number' && typeof v.sample === 'number' && typeof v.label === 'string' ? (v as EvolvePreviewMeta) : null
}

/** Keeps the server's preview selection (candidate and sample) in step with the store, and reads it back after a reload. */
function usePreviewSync(jobId: string | null, nSamples: number): void {
  const selected = useEvolve((e) => e.selected)
  const sample = useEvolve((e) => e.sample)
  const [synced, setSynced] = useState<string | null>(null)
  const sampleRef = useRef(sample)
  sampleRef.current = sample

  useEffect(() => {
    if (!jobId) return
    let live = true
    setSynced(null)
    void getPreview(jobId).then((r) => {
      if (!live) return
      if (r.ok) {
        useEvolve.getState().setSample(r.data.sample)
        useEvolve.getState().select(r.data.cand ?? null)
      }
      setSynced(jobId)
    })
    return () => {
      live = false
    }
  }, [jobId])

  useEffect(() => {
    if (!jobId || synced !== jobId) return
    const t = setTimeout(async () => {
      const r = await putPreview(jobId, selected, sample)
      if (r.ok) return
      if (r.status === 404 && selected != null) {
        toast('That candidate is gone from the server. Following the champion again.')
        useEvolve.getState().select(null)
      } else if (r.status === 422 && nSamples > 0 && sampleRef.current >= nSamples) useEvolve.getState().setSample(nSamples - 1)
    }, SAMPLE_DEBOUNCE_MS)
    return () => clearTimeout(t)
  }, [jobId, synced, selected, sample, nSamples])
}

export function PreviewPanel() {
  const jobId = useEvolve((e) => e.jobId)
  const n = useEvolve((e) => e.detail?.n_samples ?? 0)
  const benchId = useEvolve((e) => e.detail?.benchmark_id ?? null)
  const sample = useEvolve((e) => e.sample)
  const [meta, setMeta] = useState<EvolvePreviewMeta | null>(null)
  const { data: bench } = useBenchmarkInfo(benchId)
  usePreviewSync(jobId, n)
  useEffect(() => setMeta(null), [jobId])

  const info = bench?.samples[sample]
  const last = Math.max(0, n - 1)
  const set = (v: number) => useEvolve.getState().setSample(Math.min(last, Math.max(0, Math.round(v))))
  const shown = useMemo(() => {
    // the frame's own meta wins once it matches the requested sample; until then the benchmark's list answers
    if (meta && meta.sample === sample) return { label: meta.label, holdout: meta.holdout, bbox: meta.gt_bbox ?? null, info: meta.info, cand: meta.cand, gen: meta.generation }
    return info ? { label: info.label, holdout: info.holdout, bbox: info.bbox ?? null, info: '', cand: meta?.cand ?? null, gen: meta?.generation ?? null } : null
  }, [meta, sample, info])

  if (!jobId) return <EmptyState icon={<Eye />} title="No preview yet" description="Start an evolution to see candidates drawn on the benchmark samples." />
  return (
    <div className={s.preview} data-testid="evolve-preview">
      <StreamCanvas
        key={`evolve.preview:${jobId}`}
        streamKey={`evolve.preview:${jobId}`}
        className={s.previewFrame}
        fit="contain"
        onFrame={(f) => {
          const m = asPreviewMeta(f.meta)
          if (m) setMeta((p) => (p && p.cand === m.cand && p.sample === m.sample && p.generation === m.generation && p.info === m.info ? p : m))
        }}
      />
      <div className={s.scrub}>
        <IconButton size="sm" label="Previous sample" keys="," icon={<ChevronLeft />} disabled={sample <= 0} onClick={() => set(sample - 1)} />
        <Slider aria-label="Sample" value={Math.min(sample, last)} min={0} max={last} step={1} disabled={n <= 1} onChange={set} />
        <IconButton size="sm" label="Next sample" keys="." icon={<ChevronRight />} disabled={sample >= last} onClick={() => set(sample + 1)} />
      </div>
      <div className={s.previewInfo} data-testid="evolve-preview-info">
        {shown ? (
          <>
            <span className={s.badges}>
              <Badge variant="outline">{shown.label || 'unlabelled'}</Badge>
              {shown.holdout && <Badge variant="neutral">holdout</Badge>}
              {shown.cand != null && <span className={s.mono}>candidate #{shown.cand}</span>}
            </span>
            <span className={s.note}>{shown.bbox ? `GT box ${shown.bbox.join(', ')} (drawn in the frame)` : 'No ground-truth box (negative sample)'}</span>
            {shown.info && <span className={s.note}>{shown.info}</span>}
          </>
        ) : (
          <span className={s.note}>Waiting for the first frame…</span>
        )}
      </div>
    </div>
  )
}
