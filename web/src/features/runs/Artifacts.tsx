import { Download, Eye, X } from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { Button, cx, EmptyState, Spinner } from '../../ds'
import { formatBytes } from '../../lib/format'
import { artifactUrl, formatPreview, previewKind, type ArtifactInfo, type PreviewKind } from './model'
import s from './Runs.module.css'

function TextPreview({ url, kind }: { url: string; kind: 'json' | 'text' }) {
  const q = useQuery({
    queryKey: ['runs', 'artifact-text', url] as const,
    staleTime: 30_000,
    retry: false,
    queryFn: async () => {
      const res = await fetch(url)
      if (!res.ok) throw new Error(res.status === 404 ? 'This artifact no longer exists.' : `Could not load (${res.status})`)
      return formatPreview(kind, await res.text())
    },
  })
  if (q.isPending) return <Spinner size={14} label="Loading preview" />
  if (q.isError) return <p className={s.err}>{(q.error as Error).message}</p>
  // Text node only: artifact content is never interpreted as markup.
  return <pre className={s.pre} data-testid="artifact-text">{q.data}</pre>
}

function Preview({ runId, a, kind }: { runId: string; a: ArtifactInfo; kind: PreviewKind }) {
  const url = artifactUrl(runId, a.name)
  if (kind === 'image') return <img className={s.previewImg} data-testid="artifact-image" alt={a.name} src={url} />
  return <TextPreview url={url} kind={kind} />
}

export function Artifacts({ runId, items, truncated }: { runId: string; items: ArtifactInfo[]; truncated: boolean }) {
  const [filter, setFilter] = useState('')
  const [open, setOpen] = useState<string | null>(null)
  const shown = useMemo(() => items.filter((a) => a.name.toLowerCase().includes(filter.trim().toLowerCase())), [items, filter])
  if (!items.length) return <EmptyState title="No artifacts" description="Files a run writes (models, plots, reports) are listed here." />
  return (
    <div data-testid="artifacts">
      {items.length > 8 && <input className={cx(s.input, s.artFilter)} aria-label="Filter artifacts" placeholder="Filter artifacts" value={filter} onChange={(e) => setFilter(e.target.value)} />}
      <div className={s.artList} role="list">
        {shown.map((a) => {
          const kind = previewKind(a)
          const isOpen = open === a.name
          return (
            <div key={a.name} role="listitem" className={s.artItem} data-testid="artifact-row">
              <div className={s.artRow}>
                <span className={s.artName} title={a.name}>{a.name}</span>
                <span className={s.dim}>{a.media_type}</span>
                <span className={cx(s.num, s.artSize)}>{formatBytes(a.size)}</span>
                {kind ? (
                  <Button size="sm" variant="ghost" icon={isOpen ? <X /> : <Eye />} aria-expanded={isOpen} onClick={() => setOpen(isOpen ? null : a.name)} aria-label={`${isOpen ? 'Close preview of' : 'Preview'} ${a.name}`}>
                    {isOpen ? 'Close' : 'Preview'}
                  </Button>
                ) : (
                  <span className={s.dim} title="Only small JSON, text and image files are previewed">no preview</span>
                )}
                <a className={s.dl} href={artifactUrl(runId, a.name)} download={a.name.split('/').pop()} aria-label={`Download ${a.name}`}>
                  <Download size={13} />
                </a>
              </div>
              {isOpen && kind && <div className={s.artPreview}><Preview runId={runId} a={a} kind={kind} /></div>}
            </div>
          )
        })}
        {shown.length === 0 && <p className={s.dim}>No artifact matches "{filter}".</p>}
      </div>
      {truncated && <p className={s.dim}>The list is cut off at {items.length} files.</p>}
    </div>
  )
}
