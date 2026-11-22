import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RcjSocket, useConnection } from './socket'

class MockWS {
  static instances: MockWS[] = []
  readyState = 0
  binaryType = ''
  sent: Record<string, unknown>[] = []
  onopen: (() => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  onmessage: ((ev: { data: unknown }) => void) | null = null
  url: string
  constructor(url: string) {
    this.url = url
    MockWS.instances.push(this)
  }
  send(data: string) {
    this.sent.push(JSON.parse(data))
  }
  close() {
    this.readyState = 3
  }
  // test helpers
  open() {
    this.readyState = 1
    this.onopen?.()
  }
  drop() {
    this.readyState = 3
    this.onclose?.()
  }
  recv(msg: unknown) {
    this.onmessage?.({ data: typeof msg === 'string' ? msg : JSON.stringify(msg) })
  }
  types() {
    return this.sent.map((m) => m.t)
  }
}

const make = () =>
  new RcjSocket({ url: 'ws://x/ws', WebSocketImpl: MockWS as unknown as typeof WebSocket, clientId: 'c1' })

beforeEach(() => {
  vi.useFakeTimers()
  MockWS.instances = []
  useConnection.setState({ state: 'connecting', rtt: null, fps: 0 })
})
afterEach(() => vi.useRealTimers())

describe('RcjSocket', () => {
  it('says hello on open, then replays topic and stream subscriptions after a reconnect', () => {
    const sock = make()
    const off = sock.subscribeTopic('jobs', () => {})
    sock.subscribeTopic('events', () => {})
    sock.subscribeStream({ key: 'arena.main', w: 640, h: 480, dpr: 2 })
    sock.connect()

    const a = MockWS.instances[0]
    a.open()
    expect(a.types().slice(0, 2)).toEqual(['hello', 'sub'])
    expect(a.sent[0]).toMatchObject({ t: 'hello', client_id: 'c1' })
    expect(a.sent.filter((m) => m.t === 'sub').map((m) => m.topic)).toEqual(['jobs', 'events'])
    expect(a.sent.find((m) => m.t === 'stream.sub')).toMatchObject({ key: 'arena.main', w: 640, h: 480, dpr: 2 })
    expect(useConnection.getState().state).toBe('open')

    a.drop()
    expect(useConnection.getState().state).toBe('reconnecting')
    vi.advanceTimersByTime(499)
    expect(MockWS.instances).toHaveLength(1)
    vi.advanceTimersByTime(1)
    expect(MockWS.instances).toHaveLength(2)

    off() // unsubscribed while offline: must not be replayed
    const b = MockWS.instances[1]
    b.open()
    expect(b.types()[0]).toBe('hello')
    expect(b.sent.filter((m) => m.t === 'sub').map((m) => m.topic)).toEqual(['events'])
    expect(b.sent.find((m) => m.t === 'stream.sub')).toMatchObject({ key: 'arena.main' })
    sock.close()
  })

  it('backs off exponentially from 0.5 s up to 5 s and resets after a successful open', () => {
    const sock = make()
    sock.connect()
    const delays: number[] = []
    for (let i = 0; i < 6; i++) {
      MockWS.instances.at(-1)!.drop()
      let waited = 0
      const n = MockWS.instances.length
      while (MockWS.instances.length === n) {
        vi.advanceTimersByTime(100)
        waited += 100
      }
      delays.push(waited)
    }
    expect(delays).toEqual([500, 1000, 2000, 4000, 5000, 5000])
    MockWS.instances.at(-1)!.open()
    MockWS.instances.at(-1)!.drop()
    const n = MockWS.instances.length
    vi.advanceTimersByTime(500)
    expect(MockWS.instances).toHaveLength(n + 1)
    sock.close()
  })

  it('routes topic pushes, pings every 2 s and records rtt', () => {
    const sock = make()
    const got: unknown[] = []
    sock.subscribeTopic('jobs', (d) => got.push(d))
    sock.connect()
    const ws = MockWS.instances[0]
    ws.open()
    ws.recv({ t: 'topic', name: 'jobs', data: { type: 'snapshot', jobs: [] } })
    ws.recv({ t: 'topic', name: 'other', data: 1 })
    expect(got).toEqual([{ type: 'snapshot', jobs: [] }])

    const pings = () => ws.sent.filter((m) => m.t === 'ping')
    const before = pings().length
    vi.advanceTimersByTime(2000)
    expect(pings().length).toBe(before + 1)
    const last = pings().at(-1)!
    ws.recv({ t: 'pong', id: last.id, server_time_ms: 1 })
    expect(useConnection.getState().rtt).not.toBeNull()
    sock.close()
  })

  it('hands binary frames to onBinary handlers and counts fps', () => {
    const sock = make()
    const frames: ArrayBuffer[] = []
    sock.onBinary((b) => frames.push(b))
    sock.connect()
    const ws = MockWS.instances[0]
    ws.open()
    ws.onmessage?.({ data: new ArrayBuffer(8) })
    ws.onmessage?.({ data: new ArrayBuffer(8) })
    expect(frames).toHaveLength(2)
    vi.advanceTimersByTime(1000)
    expect(useConnection.getState().fps).toBe(2)
    sock.close()
  })

  it('maps stream.ok to the subscription and unsubscribes by sid', () => {
    const sock = make()
    sock.connect()
    const ws = MockWS.instances[0]
    ws.open()
    const h = sock.subscribeStream({ key: 'cam.left', w: 10, h: 10 })
    ws.recv({ t: 'stream.ok', key: 'cam.left', sid: 7 })
    expect(h.sid).toBe(7)
    h.unsubscribe()
    expect(ws.sent.at(-1)).toEqual({ t: 'stream.unsub', sid: 7 })
    sock.close()
  })
})
