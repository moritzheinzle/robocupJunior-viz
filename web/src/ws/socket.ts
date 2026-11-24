import { create } from 'zustand'
import { getWsUrl } from '../lib/serverConfig'

export type ConnState = 'connecting' | 'open' | 'reconnecting'

interface ConnectionStore {
  state: ConnState
  /** Last ping round trip in ms (null until the first pong). */
  rtt: number | null
  /** Binary frames received during the last second. */
  fps: number
}

export const useConnection = create<ConnectionStore>(() => ({ state: 'connecting', rtt: null, fps: 0 }))

export interface StreamSubOpts {
  key: string
  w: number
  h: number
  dpr?: number
  quality?: 'low' | 'high'
}

/** Server JSON message (loosely typed; the discriminant is `t`). */
export interface ServerMsg {
  t: string
  [k: string]: unknown
}

export interface StreamHandle {
  readonly opts: StreamSubOpts
  /** Server-assigned stream id once `stream.ok` arrived on the current connection. */
  readonly sid: number | undefined
  resize(w: number, h: number, dpr?: number): void
  keyframe(): void
  ack(seq?: number): void
  unsubscribe(): void
}

export interface SocketOptions {
  url?: string
  WebSocketImpl?: typeof WebSocket
  pingMs?: number
  backoffMinMs?: number
  backoffMaxMs?: number
  connectTimeoutMs?: number
  clientId?: string
}

interface TopicEntry {
  handlers: Set<(data: unknown) => void>
}

interface StreamEntry extends StreamHandle {
  sid: number | undefined
  onOk?: (msg: ServerMsg) => void
}

function defaultUrl(): string {
  return getWsUrl()
}

/**
 * The one WebSocket of the app. Reconnects with exponential backoff, says hello on open and replays every active
 * topic and stream subscription. Generic on purpose: binary frames (P0.8) plug in through `onBinary`, any other
 * JSON message through `onMessage`.
 */
export class RcjSocket {
  private ws: WebSocket | null = null
  private attempts = 0
  private everOpened = false
  private stopped = true
  private retryTimer: ReturnType<typeof setTimeout> | undefined
  private connectTimer: ReturnType<typeof setTimeout> | undefined
  private pingTimer: ReturnType<typeof setInterval> | undefined
  private fpsTimer: ReturnType<typeof setInterval> | undefined
  private frames = 0
  private readonly topics = new Map<string, TopicEntry>()
  private readonly streams = new Set<StreamEntry>()
  private readonly binaryHandlers = new Set<(data: ArrayBuffer) => void>()
  private readonly messageHandlers = new Set<(msg: ServerMsg) => void>()
  private readonly opts: Required<Omit<SocketOptions, 'WebSocketImpl' | 'url'>> & SocketOptions

  constructor(opts: SocketOptions = {}) {
    this.opts = {
      pingMs: 2000,
      backoffMinMs: 500,
      backoffMaxMs: 5000,
      connectTimeoutMs: 4000,
      clientId: opts.clientId ?? Math.random().toString(36).slice(2, 10),
      ...opts,
    }
  }

  get isOpen(): boolean {
    return this.ws?.readyState === 1
  }

  connect(): void {
    if (!this.stopped) return
    this.stopped = false
    this.open()
  }

  close(): void {
    this.stopped = true
    clearTimeout(this.retryTimer)
    clearTimeout(this.connectTimer)
    this.stopTimers()
    const ws = this.ws
    this.ws = null
    if (ws) {
      ws.onopen = ws.onclose = ws.onerror = ws.onmessage = null
      ws.close()
    }
  }

  /** Send a JSON message; returns false (and drops it) when the socket is not open. */
  send(msg: { t: string; [k: string]: unknown }): boolean {
    if (!this.isOpen) return false
    this.ws!.send(JSON.stringify(msg))
    return true
  }

  /** Subscribe to a topic. The `sub` is sent once per topic (reference counted) and replayed on reconnect. */
  subscribeTopic(name: string, handler: (data: unknown) => void): () => void {
    let entry = this.topics.get(name)
    if (!entry) {
      entry = { handlers: new Set() }
      this.topics.set(name, entry)
      this.send({ t: 'sub', topic: name })
    }
    entry.handlers.add(handler)
    return () => {
      const e = this.topics.get(name)
      if (!e || !e.handlers.delete(handler) || e.handlers.size > 0) return
      this.topics.delete(name)
      this.send({ t: 'unsub', topic: name })
    }
  }

  /** Subscribe to a binary stream; re-sent on every reconnect (the server then forces a keyframe). */
  subscribeStream(opts: StreamSubOpts, onOk?: (msg: ServerMsg) => void): StreamHandle {
    const send = (m: { t: string; [k: string]: unknown }) => this.send(m)
    const streams = this.streams
    const entry: StreamEntry = {
      opts: { ...opts },
      sid: undefined,
      onOk,
      resize(w, h, dpr) {
        entry.opts.w = w
        entry.opts.h = h
        if (dpr != null) entry.opts.dpr = dpr
        if (entry.sid != null) send({ t: 'stream.resize', sid: entry.sid, w, h, dpr })
      },
      keyframe() {
        if (entry.sid != null) send({ t: 'stream.keyframe', sid: entry.sid })
      },
      ack(seq) {
        if (entry.sid != null) send({ t: 'stream.ack', sid: entry.sid, seq })
      },
      unsubscribe() {
        if (!streams.delete(entry)) return
        if (entry.sid != null) send({ t: 'stream.unsub', sid: entry.sid })
        entry.sid = undefined
      },
    }
    this.streams.add(entry)
    this.sendStreamSub(entry)
    return entry
  }

  /** Receive every binary message (stream frames). Returns the unsubscribe function. */
  onBinary(cb: (data: ArrayBuffer) => void): () => void {
    this.binaryHandlers.add(cb)
    return () => this.binaryHandlers.delete(cb)
  }

  /** Receive every JSON message that is not a plain topic push or a pong. */
  onMessage(cb: (msg: ServerMsg) => void): () => void {
    this.messageHandlers.add(cb)
    return () => this.messageHandlers.delete(cb)
  }

  // internals

  private open(): void {
    const Impl = this.opts.WebSocketImpl ?? WebSocket
    const ws = new Impl(this.opts.url ?? defaultUrl())
    ws.binaryType = 'arraybuffer'
    this.ws = ws
    clearTimeout(this.connectTimer)
    this.connectTimer = setTimeout(() => {
      if (this.ws === ws && ws.readyState === 0) {
        try {
          ws.close()
        } catch {
          // ignore
        }
        ws.onclose?.(new CloseEvent('close'))
      }
    }, this.opts.connectTimeoutMs)
    ws.onopen = () => {
      clearTimeout(this.connectTimer)
      this.attempts = 0
      this.everOpened = true
      useConnection.setState({ state: 'open' })
      this.send({ t: 'hello', client_id: this.opts.clientId, caps: { h264: typeof VideoDecoder !== 'undefined' } })
      this.replay()
      this.startTimers()
    }
    ws.onmessage = (ev: MessageEvent) => this.onWsMessage(ev.data)
    ws.onclose = () => {
      if (this.ws !== ws) return
      clearTimeout(this.connectTimer)
      this.ws = null
      this.stopTimers()
      for (const s of this.streams) s.sid = undefined
      if (this.stopped) return
      useConnection.setState({ state: this.everOpened ? 'reconnecting' : 'connecting', rtt: null, fps: 0 })
      const delay = Math.min(this.opts.backoffMaxMs, this.opts.backoffMinMs * 2 ** this.attempts)
      this.attempts++
      this.retryTimer = setTimeout(() => this.open(), delay)
    }
    ws.onerror = () => {
      /* onclose follows and drives the reconnect */
    }
  }

  private replay(): void {
    for (const name of this.topics.keys()) this.send({ t: 'sub', topic: name })
    for (const s of this.streams) this.sendStreamSub(s)
  }

  private sendStreamSub(s: StreamEntry): void {
    const { key, w, h, dpr, quality } = s.opts
    this.send({ t: 'stream.sub', key, w, h, dpr, quality })
  }

  private onWsMessage(data: unknown): void {
    if (typeof data !== 'string') {
      this.frames++
      for (const h of this.binaryHandlers) h(data as ArrayBuffer)
      return
    }
    let msg: ServerMsg
    try {
      msg = JSON.parse(data) as ServerMsg
    } catch {
      return
    }
    switch (msg.t) {
      case 'topic': {
        const handlers = this.topics.get(msg.name as string)?.handlers
        if (handlers) for (const h of handlers) h(msg.data)
        return
      }
      case 'pong': {
        if (typeof msg.id === 'number') useConnection.setState({ rtt: Math.max(0, performance.now() - msg.id) })
        return
      }
      case 'stream.ok': {
        for (const s of this.streams) {
          if (s.sid == null && s.opts.key === msg.key) {
            s.sid = msg.sid as number
            s.onOk?.(msg)
            break
          }
        }
        break
      }
    }
    for (const h of this.messageHandlers) h(msg)
  }

  private startTimers(): void {
    this.stopTimers()
    this.pingTimer = setInterval(() => this.send({ t: 'ping', id: performance.now() }), this.opts.pingMs)
    this.send({ t: 'ping', id: performance.now() })
    this.frames = 0
    this.fpsTimer = setInterval(() => {
      const fps = this.frames
      this.frames = 0
      if (useConnection.getState().fps !== fps) useConnection.setState({ fps })
    }, 1000)
  }

  private stopTimers(): void {
    clearInterval(this.pingTimer)
    clearInterval(this.fpsTimer)
  }
}

/** The app-wide socket; `socket.connect()` is called once from main.tsx. */
export const socket = new RcjSocket()
