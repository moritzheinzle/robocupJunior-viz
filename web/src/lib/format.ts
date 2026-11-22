/** Round-trip time, e.g. "12 ms". */
export function formatMs(ms: number | null | undefined): string {
  if (ms == null) return '–'
  return ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`
}

/** Fraction 0..1 as a percentage, e.g. "42%". */
export function formatPercent(frac: number | null | undefined): string {
  if (frac == null) return '–'
  return `${Math.round(frac * 100)}%`
}

/** Byte count as "512 B" / "3.4 kB" / "1.2 MB". */
export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(n < 10 * 1024 ? 1 : 0)} kB`
  return `${(n / 1024 / 1024).toFixed(1)} MB`
}

/** Seconds as "1m 05s" / "42s". */
export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds))
  if (s < 60) return `${s}s`
  const m = Math.floor(s / 60)
  return `${m}m ${String(s % 60).padStart(2, '0')}s`
}
