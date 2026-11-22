import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { Spinner, cx } from '../../ds'
import { socket } from '../../ws/socket'
import { StreamController, type DrawnFrame, type Fit } from '../../ws/streams'
import s from './StreamCanvas.module.css'

export interface StreamCanvasProps {
  streamKey: string
  fit?: Fit
  /** Per-frame SVG overlay (detections, ROIs). Drawn in the frame's pixel space, so it stays crisp at any DPR. */
  overlay?: (meta: unknown, size: { w: number; h: number }) => ReactNode
  /** Takes pointer input (touch-action none, grab cursor, focusable). Handlers live on the parent. */
  interactive?: boolean
  onFrame?: (f: DrawnFrame) => void
  className?: string
  style?: CSSProperties
  quality?: 'low' | 'high'
  children?: ReactNode
}

/**
 * Renders a server stream into a DPR-sized canvas. Sets `data-ready="1"` once the first frame has been drawn.
 * Subscribes while mounted and visible (IntersectionObserver and the Page Visibility API).
 */
export function StreamCanvas({ streamKey, fit = 'contain', overlay, interactive, onFrame, className, style, quality, children }: StreamCanvasProps) {
  const root = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const ctl = useRef<StreamController | null>(null)
  const onFrameRef = useRef(onFrame)
  onFrameRef.current = onFrame
  const wantMeta = overlay != null
  const [ready, setReady] = useState(false)
  const [frame, setFrame] = useState<{ meta: unknown; w: number; h: number } | null>(null)

  useEffect(() => {
    const el = root.current!
    const c = new StreamController({
      socket,
      key: streamKey,
      canvas: canvas.current!,
      fit,
      quality,
      onFrame: (f) => {
        setReady(true)
        if (wantMeta) setFrame({ meta: f.meta, w: f.header.width, h: f.header.height })
        onFrameRef.current?.(f)
      },
    })
    ctl.current = c

    let intersecting = true
    const update = () => c.setActive(intersecting && !document.hidden)
    // backing store = css size x devicePixelRatio (devicePixelContentBoxSize is not used: it ignores emulated DPR)
    const measure = () => {
      const r = el.getBoundingClientRect()
      c.setSize(r.width, r.height, window.devicePixelRatio || 1)
    }
    const ro = new ResizeObserver(() => measure())
    ro.observe(el, { box: 'content-box' })
    // devicePixelRatio changes (zoom, moving between monitors) do not resize the element: watch the media query.
    let mq: MediaQueryList | null = null
    const watchDpr = () => {
      mq?.removeEventListener('change', onDpr)
      mq = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
      mq.addEventListener('change', onDpr)
    }
    const onDpr = () => {
      measure()
      watchDpr()
    }
    watchDpr()
    const io = new IntersectionObserver((es) => {
      intersecting = es[es.length - 1]?.isIntersecting ?? true
      update()
    })
    io.observe(el)
    document.addEventListener('visibilitychange', update)
    measure()
    update()
    return () => {
      ro.disconnect()
      io.disconnect()
      mq?.removeEventListener('change', onDpr)
      document.removeEventListener('visibilitychange', update)
      c.destroy()
      ctl.current = null
    }
    // fit/quality changes are applied below / ignored until remount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [streamKey, wantMeta])

  useEffect(() => ctl.current?.setFit(fit), [fit])

  return (
    <div ref={root} className={cx(s.root, interactive && s.interactive, className)} style={style} data-stream={streamKey} data-ready={ready ? '1' : undefined}>
      <canvas ref={canvas} className={s.canvas} />
      {overlay && frame && (
        <svg className={s.overlay} viewBox={`0 0 ${frame.w} ${frame.h}`} preserveAspectRatio={fit === 'cover' ? 'xMidYMid slice' : 'xMidYMid meet'}>
          {overlay(frame.meta, { w: frame.w, h: frame.h })}
        </svg>
      )}
      {!ready && (
        <div className={s.placeholder} aria-hidden>
          <Spinner size={16} />
        </div>
      )}
      {children}
    </div>
  )
}
