import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import { Dialog, PropRow, Section, Spinner, Stack, Stat } from '../ds'
import { formatDuration, formatMs } from '../lib/format'
import { useScope } from '../lib/hotkeys'
import { useConnection } from '../ws/socket'
import { useUi } from './uiStore'

export function BackendStatsDialog() {
  const open = useUi((u) => u.statsOpen)
  const setOpen = useUi((u) => u.setStatsOpen)
  const rxFps = useConnection((c) => c.fps)
  const rtt = useConnection((c) => c.rtt)
  useScope('dialog', open)

  const { data, isLoading } = useQuery({
    queryKey: ['backend-stats'],
    queryFn: async () => (await api.GET('/api/stats')).data ?? null,
    enabled: open,
    refetchInterval: open ? 1_000 : false,
  })

  const totalMs = data ? data.render_ms + data.resolve_ms + data.readback_ms + data.encode_ms : 0

  return (
    <Dialog open={open} onOpenChange={setOpen} title="Backend Stats" width={540}>
      {isLoading && !data ? (
        <Stack row gap={2} align="center">
          <Spinner size={14} />
          <span>Loading backend stats…</span>
        </Stack>
      ) : data ? (
        <Stack gap={4} data-testid="backend-stats-body">
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 12 }}>
            <Stat label="Engine FPS" value={data.sim_fps} unit="fps" />
            <Stat label="CPU Usage" value={data.cpu_pct.toFixed(1)} unit="%" />
            <Stat label="Memory (RSS)" value={data.rss_mb.toFixed(0)} unit="MB" />
            <Stat label="Pipeline" value={totalMs.toFixed(1)} unit="ms" />
          </div>

          <Section title="Render & Stream Pipeline">
            <PropRow label="Received / Ping">
              <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                {rxFps} fps · {formatMs(rtt)}
              </span>
            </PropRow>
            <PropRow label="Stage Timings">
              <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                render {data.render_ms.toFixed(2)} ms · resolve {data.resolve_ms.toFixed(2)} ms · readback {data.readback_ms.toFixed(2)} ms · encode {data.encode_ms.toFixed(2)} ms
              </span>
            </PropRow>
            <PropRow label="JPEG Output">
              <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                {data.encoded_kb.toFixed(1)} kB · {data.encodes.toLocaleString('en')} encodes · {data.cache_hits.toLocaleString('en')} cache hits
              </span>
            </PropRow>
            <PropRow label="Acceleration">
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                {data.h264_encoder ? `H.264 (${data.h264_encoder}) · ` : ''}{data.turbojpeg ? 'TurboJPEG' : 'OpenCV JPEG'} · {data.async_readback ? 'Async PBO' : 'Sync Readback'}
              </span>
            </PropRow>
          </Section>

          <Section title="Process & System">
            <PropRow label="Uptime / Ticks">
              <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                {formatDuration(data.uptime_s)} · {data.tick_count.toLocaleString('en')} ticks · {data.sim_speed}x speed
              </span>
            </PropRow>
            <PropRow label="Process">
              <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                PID {data.pid} · {data.threads} threads · {data.cpu_count} cores · Python {data.python} ({data.platform})
              </span>
            </PropRow>
            <PropRow label="GL Backend">
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                {data.gl_backend.toUpperCase()} — {data.gl_renderer || 'unknown'}
              </span>
            </PropRow>
          </Section>

          <Section title="Activity">
            <PropRow label="Subscriptions">
              <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                {data.subscribers} active stream{data.subscribers === 1 ? '' : 's'}
              </span>
            </PropRow>
            <PropRow label="Jobs & Runs">
              <span className="tnum" style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)' }}>
                {data.jobs_active} active / {data.jobs_total} total jobs · {data.runs_count} stored runs
              </span>
            </PropRow>
          </Section>
        </Stack>
      ) : (
        <span>Stats unavailable.</span>
      )}
    </Dialog>
  )
}
