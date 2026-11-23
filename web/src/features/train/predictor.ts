/**
 * Live predict with debounce and stale-response handling: only the answer to the newest request is delivered.
 * A request in flight when a newer one is made is aborted, and its answer is dropped even if it arrives anyway.
 */
export interface PredictorOptions<Req, Res> {
  run: (req: Req, signal: AbortSignal) => Promise<Res>
  onResult: (res: Res, req: Req) => void
  onError?: (err: unknown, req: Req) => void
  /** Called with true while the newest request is pending (debounce or in flight). */
  onBusy?: (busy: boolean) => void
  delayMs?: number
}

export class LivePredictor<Req, Res> {
  private seq = 0
  private timer: ReturnType<typeof setTimeout> | null = null
  private ctl: AbortController | null = null
  private disposed = false

  private readonly opts: PredictorOptions<Req, Res>

  constructor(opts: PredictorOptions<Req, Res>) {
    this.opts = opts
  }

  /** Schedule a prediction; supersedes everything before it. */
  request(req: Req, immediate = false): void {
    if (this.disposed) return
    const id = ++this.seq
    this.ctl?.abort()
    this.ctl = null
    if (this.timer) clearTimeout(this.timer)
    this.opts.onBusy?.(true)
    const fire = () => {
      this.timer = null
      const ctl = new AbortController()
      this.ctl = ctl
      this.opts.run(req, ctl.signal).then(
        (res) => {
          if (id !== this.seq || this.disposed) return // stale
          this.ctl = null
          this.opts.onBusy?.(false)
          this.opts.onResult(res, req)
        },
        (err) => {
          if (id !== this.seq || this.disposed) return
          this.ctl = null
          this.opts.onBusy?.(false)
          this.opts.onError?.(err, req)
        },
      )
    }
    if (immediate || !(this.opts.delayMs ?? 120)) fire()
    else this.timer = setTimeout(fire, this.opts.delayMs ?? 120)
  }

  /** Drop anything pending or in flight (answers that still arrive are ignored). */
  cancel(): void {
    this.seq++
    this.ctl?.abort()
    this.ctl = null
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    this.opts.onBusy?.(false)
  }

  dispose(): void {
    this.cancel()
    this.disposed = true
  }
}
