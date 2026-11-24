import { H264FrameDecoder } from './h264Decoder'
import { Codec, Flag, mimeForCodec, parseFrame, type Frame, type FrameHeader } from './protocol'
import type { ServerMsg, StreamHandle, StreamSubOpts } from './socket'

export type Fit = 'contain' | 'cover'

/** The part of RcjSocket a stream needs (narrowed so tests can fake it). */
export interface StreamSocket {
  subscribeStream(opts: StreamSubOpts, onOk?: (msg: ServerMsg) => void): StreamHandle
  onBinary(cb: (data: ArrayBuffer) => void): () => void
}

export interface DrawnFrame {
  header: FrameHeader
  meta: unknown
}

export interface StreamControllerOptions {
  socket: StreamSocket
  key: string
  canvas: HTMLCanvasElement
  fit?: Fit
  quality?: 'low' | 'high'
  /** Called right after a frame was drawn (and acked). */
  onFrame?: (f: DrawnFrame) => void
  resizeDebounceMs?: number
  /** Injectable for tests. */
  decode?: (blob: Blob) => Promise<ImageBitmap>
  raf?: (cb: () => void) => number
  caf?: (id: number) => void
}

const MAX_DIM = 4096

/** Where a `iw`x`ih` image lands in a `cw`x`ch` box. `cover` crops, `contain` letterboxes, neither distorts. */
export function fitRect(iw: number, ih: number, cw: number, ch: number, fit: Fit): [number, number, number, number] {
  const k = fit === 'cover' ? Math.max(cw / iw, ch / ih) : Math.min(cw / iw, ch / ih)
  const w = iw * k
  const h = ih * k
  return [(cw - w) / 2, (ch - h) / 2, w, h]
}

/**
 * One stream subscription drawn into one canvas (the framework-free core of `<StreamCanvas>`).
 *
 * - The last drawn ImageBitmap is retained (closed only when replaced) and redrawn synchronously whenever the
 *   canvas backing store is resized, because assigning `canvas.width` clears it. This is the client half of the
 *   black-canvas fix; the server half forces a frame on `stream.resize`.
 * - Decoding keeps one frame in flight plus one pending (older pending frames are dropped but still acked, so
 *   the server gets its credit back). Drawing happens in rAF and is followed by `stream.ack`.
 */
export class StreamController {
  private readonly o: StreamControllerOptions
  private readonly ctx: CanvasRenderingContext2D | null
  private readonly h264 = new H264FrameDecoder()
  private fit: Fit
  private handle: StreamHandle | null = null
  private off: (() => void) | null = null
  private retained: ImageBitmap | null = null
  private queued: { bmp: ImageBitmap; frame: Frame } | null = null
  private inflight = false
  private pending: Frame | null = null
  private pendingH264: Frame[] = []
  private raf = 0
  private resizeTimer: ReturnType<typeof setTimeout> | undefined
  private cssW = 0
  private cssH = 0
  private dpr = 1
  private active = false
  private everSubscribed = false
  private destroyed = false

  constructor(opts: StreamControllerOptions) {
    this.o = opts
    this.fit = opts.fit ?? 'contain'
    this.ctx = opts.canvas.getContext('2d')
    this.off = opts.socket.onBinary((d) => this.onBinary(d))
  }

  get hasFrame(): boolean {
    return this.retained != null
  }

  get subscribed(): boolean {
    return this.handle != null
  }

  setFit(fit: Fit): void {
    if (fit === this.fit) return
    this.fit = fit
    this.redraw()
  }

  /** Canvas size in CSS pixels and the device pixel ratio; the backing store becomes css size x dpr. */
  setSize(cssW: number, cssH: number, dpr: number): void {
    const w = clampDim(cssW * dpr)
    const h = clampDim(cssH * dpr)
    const changed = this.cssW !== cssW || this.cssH !== cssH || this.dpr !== dpr || this.o.canvas.width !== w || this.o.canvas.height !== h
    this.cssW = cssW
    this.cssH = cssH
    this.dpr = dpr
    if (w < 1 || h < 1 || !changed) return
    const cv = this.o.canvas
    if (cv.width !== w || cv.height !== h) {
      cv.width = w
      cv.height = h
      this.redraw() // assigning width/height cleared the canvas: repaint synchronously, before the next paint
    }
    if (this.handle) {
      clearTimeout(this.resizeTimer)
      this.resizeTimer = setTimeout(() => this.handle?.resize(w, h, dpr), this.o.resizeDebounceMs ?? 100)
    } else this.sync()
  }

  /** Visible (in the viewport and the tab) or not. Hidden streams unsubscribe; the retained bitmap stays. */
  setActive(active: boolean): void {
    if (active === this.active) return
    this.active = active
    this.sync()
  }

  destroy(): void {
    this.destroyed = true
    clearTimeout(this.resizeTimer)
    this.unsubscribe()
    this.off?.()
    this.off = null
    if (this.raf) (this.o.caf ?? cancelAnimationFrame)(this.raf)
    this.raf = 0
    this.queued?.bmp.close()
    this.queued = null
    this.pending = null
    this.pendingH264 = []
    this.retained?.close()
    this.retained = null
    this.h264.close()
  }

  /** Repaint the retained bitmap into the (possibly just cleared) canvas. */
  redraw(): void {
    const { ctx, retained } = this
    const cv = this.o.canvas
    if (!ctx || !retained || cv.width < 1 || cv.height < 1) return
    ctx.clearRect(0, 0, cv.width, cv.height)
    const [x, y, w, h] = fitRect(retained.width, retained.height, cv.width, cv.height, this.fit)
    ctx.drawImage(retained, x, y, w, h)
  }

  // internals

  private sync(): void {
    const want = this.active && this.cssW > 0 && this.cssH > 0 && this.o.canvas.width > 0
    if (want && !this.handle) this.subscribe()
    else if (!want && this.handle) this.unsubscribe()
  }

  private subscribe(): void {
    const cv = this.o.canvas
    const resub = this.everSubscribed
    this.everSubscribed = true
    const handle = this.o.socket.subscribeStream(
      { key: this.o.key, w: cv.width, h: cv.height, dpr: this.dpr, quality: this.o.quality ?? 'high' },
      // On every (re)subscription, including after a reconnect, make sure a fresh frame arrives even if the scene is idle.
      () => {
        if (resub || this.retained) handle.keyframe()
      },
    )
    this.handle = handle
  }

  private unsubscribe(): void {
    clearTimeout(this.resizeTimer)
    this.handle?.unsubscribe()
    this.handle = null
    if (this.pending) {
      this.pending = null
    }
    this.pendingH264 = []
  }

  private onBinary(data: ArrayBuffer): void {
    const h = this.handle
    if (!h || this.destroyed) return
    let frame: Frame
    try {
      frame = parseFrame(data)
    } catch {
      return
    }
    if (h.sid == null || frame.header.sid !== h.sid) return
    if (this.inflight) {
      if (frame.header.codec === Codec.H264) {
        // Never drop intermediate H.264 P-frames; only a new IDR keyframe can supersede queued frames.
        if ((frame.header.flags & Flag.KEYFRAME) !== 0 && this.pendingH264.length) {
          for (const stale of this.pendingH264) h.ack(stale.header.frameSeq)
          this.pendingH264 = []
        }
        this.pendingH264.push(frame)
      } else {
        if (this.pending) h.ack(this.pending.header.frameSeq) // dropped: give the credit back
        this.pending = frame
      }
    } else void this.decode(frame)
  }

  private async decode(frame: Frame): Promise<void> {
    const h = this.handle
    this.inflight = true
    try {
      let bmp: ImageBitmap
      if (frame.header.codec === Codec.H264) {
        bmp = await this.h264.decode(frame)
      } else {
        const mime = mimeForCodec(frame.header.codec)
        if (!mime) throw new Error(`unsupported codec ${frame.header.codec}`)
        const blob = new Blob([frame.payload], { type: mime })
        bmp = await (this.o.decode ?? ((b) => createImageBitmap(b)))(blob)
      }
      if (this.destroyed) bmp.close()
      else this.present(bmp, frame)
    } catch {
      h?.ack(frame.header.frameSeq)
      h?.keyframe()
    } finally {
      this.inflight = false
      const next = this.pendingH264.shift() ?? this.pending
      if (next === this.pending) this.pending = null
      if (next && !this.destroyed && this.handle) void this.decode(next)
    }
  }

  private present(bmp: ImageBitmap, frame: Frame): void {
    if (this.queued) {
      this.queued.bmp.close()
      this.handle?.ack(this.queued.frame.header.frameSeq) // replaced before it was drawn
    }
    this.queued = { bmp, frame }
    if (!this.raf) this.raf = (this.o.raf ?? requestAnimationFrame)(() => this.drawQueued())
  }

  private drawQueued(): void {
    this.raf = 0
    const q = this.queued
    if (!q || this.destroyed) return
    this.queued = null
    const old = this.retained
    this.retained = q.bmp
    this.redraw()
    old?.close()
    this.handle?.ack(q.frame.header.frameSeq)
    this.o.onFrame?.({ header: q.frame.header, meta: q.frame.meta })
  }
}

function clampDim(v: number): number {
  return Math.max(0, Math.min(MAX_DIM, Math.round(v)))
}
