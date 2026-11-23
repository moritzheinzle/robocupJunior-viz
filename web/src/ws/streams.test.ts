// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import fixture from './fixtures/frame.json'
import { fitRect, StreamController, type StreamSocket } from './streams'
import type { StreamHandle, StreamSubOpts } from './socket'

const bytes = (hex: string) => Uint8Array.from(hex.match(/../g)!.map((h) => parseInt(h, 16)))

/** The fixture frame re-addressed to a given sid / seq. */
function frameBuf(sid: number, seq: number): ArrayBuffer {
  const b = bytes(fixture.hex).buffer.slice(0) as ArrayBuffer
  const dv = new DataView(b)
  dv.setUint16(2, sid, true)
  dv.setUint32(4, seq, true)
  return b
}

function fakeBitmap(w = 2400, h = 1300) {
  return { width: w, height: h, close: vi.fn() } as unknown as ImageBitmap & { close: ReturnType<typeof vi.fn> }
}

function setup(opts: { decode?: (b: Blob) => Promise<ImageBitmap> } = {}) {
  const log: string[] = []
  const drawImage = vi.fn((..._a: unknown[]) => void log.push('draw'))
  const ctx = { clearRect: vi.fn(), drawImage }
  const canvas = document.createElement('canvas')
  canvas.getContext = (() => ctx) as unknown as typeof canvas.getContext
  const handle = {
    opts: {} as StreamSubOpts,
    sid: 7 as number | undefined,
    resize: vi.fn(),
    keyframe: vi.fn(),
    ack: vi.fn((..._a: unknown[]) => void log.push('ack')),
    unsubscribe: vi.fn(),
  }
  let binary: (d: ArrayBuffer) => void = () => {}
  const subs: StreamSubOpts[] = []
  const socket: StreamSocket = {
    subscribeStream: (o: StreamSubOpts) => {
      subs.push(o)
      handle.opts = o
      return handle as StreamHandle
    },
    onBinary: (cb) => {
      binary = cb
      return () => {}
    },
  }
  const rafs: (() => void)[] = []
  const ctl = new StreamController({
    socket,
    key: 'arena.main',
    canvas,
    fit: 'cover',
    raf: (cb) => rafs.push(cb),
    caf: () => {},
    decode: opts.decode ?? (async () => fakeBitmap()),
    resizeDebounceMs: 100,
  })
  const flushRaf = () => rafs.splice(0).forEach((f) => f())
  return { ctl, canvas, ctx, drawImage, handle, socket, subs, log, send: (b: ArrayBuffer) => binary(b), flushRaf }
}

const tick = () => new Promise((r) => setTimeout(r, 0))

beforeEach(() => vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] }))
afterEach(() => vi.useRealTimers())

describe('fitRect', () => {
  it('cover crops, contain letterboxes, neither distorts', () => {
    expect(fitRect(400, 300, 800, 300, 'cover')).toEqual([0, -150, 800, 600])
    expect(fitRect(400, 300, 800, 300, 'contain')).toEqual([200, 0, 400, 300])
  })
})

describe('StreamController', () => {
  it('subscribes only when active and sized, at css size x dpr', () => {
    const t = setup()
    t.ctl.setSize(600, 400, 2)
    expect(t.subs).toHaveLength(0)
    t.ctl.setActive(true)
    expect(t.subs).toEqual([{ key: 'arena.main', w: 1200, h: 800, dpr: 2, quality: 'high' }])
    t.ctl.setActive(false)
    expect(t.handle.unsubscribe).toHaveBeenCalled()
    t.ctl.setActive(true)
    expect(t.subs).toHaveLength(2)
  })

  it('redraws the retained bitmap synchronously after a resize (black-canvas fix)', async () => {
    vi.useRealTimers()
    const bmp = fakeBitmap()
    const t = setup({ decode: async () => bmp })
    t.ctl.setSize(600, 400, 1)
    t.ctl.setActive(true)
    t.send(frameBuf(7, 1))
    await tick()
    t.flushRaf()
    expect(t.drawImage).toHaveBeenCalledTimes(1)
    expect(t.drawImage.mock.calls[0][0]).toBe(bmp)

    t.drawImage.mockClear()
    t.ctl.setSize(640, 420, 1) // assigning canvas.width clears it, so the same bitmap must be drawn again right away
    expect(t.canvas.width).toBe(640)
    expect(t.drawImage).toHaveBeenCalledTimes(1)
    expect(t.drawImage.mock.calls[0][0]).toBe(bmp)
    expect(bmp.close).not.toHaveBeenCalled()
  })

  it('debounces stream.resize by 100 ms', () => {
    const t = setup()
    t.ctl.setSize(600, 400, 1)
    t.ctl.setActive(true)
    t.ctl.setSize(610, 400, 1)
    t.ctl.setSize(620, 400, 1)
    expect(t.handle.resize).not.toHaveBeenCalled()
    vi.advanceTimersByTime(99)
    expect(t.handle.resize).not.toHaveBeenCalled()
    vi.advanceTimersByTime(2)
    expect(t.handle.resize).toHaveBeenCalledTimes(1)
    expect(t.handle.resize).toHaveBeenCalledWith(620, 400, 1)
  })

  it('acks after the draw, not before', async () => {
    vi.useRealTimers()
    const t = setup()
    t.ctl.setSize(600, 400, 1)
    t.ctl.setActive(true)
    t.send(frameBuf(7, 42))
    await tick()
    expect(t.log).toEqual([])
    t.flushRaf()
    expect(t.log).toEqual(['draw', 'ack'])
    expect(t.handle.ack).toHaveBeenCalledWith(42)
  })

  it('keeps one in flight plus one pending and acks the dropped ones', async () => {
    vi.useRealTimers()
    const gates: (() => void)[] = []
    const t = setup({ decode: () => new Promise((r) => gates.push(() => r(fakeBitmap()))) })
    t.ctl.setSize(600, 400, 1)
    t.ctl.setActive(true)
    t.send(frameBuf(7, 1)) // in flight
    t.send(frameBuf(7, 2)) // pending
    t.send(frameBuf(7, 3)) // replaces 2, which is acked immediately
    expect(t.handle.ack).toHaveBeenCalledTimes(1)
    expect(t.handle.ack).toHaveBeenCalledWith(2)
    gates[0]()
    await tick()
    gates[1]()
    await tick()
    t.flushRaf()
    expect(t.handle.ack.mock.calls.map((c) => c[0])).toEqual([2, 1, 3])
  })

  it('ignores frames of other streams', async () => {
    vi.useRealTimers()
    const t = setup()
    t.ctl.setSize(600, 400, 1)
    t.ctl.setActive(true)
    t.send(frameBuf(99, 1))
    await tick()
    t.flushRaf()
    expect(t.drawImage).not.toHaveBeenCalled()
    expect(t.handle.ack).not.toHaveBeenCalled()
  })

  it('requests a keyframe (and acks) on a decode error', async () => {
    vi.useRealTimers()
    const t = setup({ decode: async () => Promise.reject(new Error('bad jpeg')) })
    t.ctl.setSize(600, 400, 1)
    t.ctl.setActive(true)
    t.send(frameBuf(7, 5))
    await tick()
    expect(t.handle.keyframe).toHaveBeenCalled()
    expect(t.handle.ack).toHaveBeenCalledWith(5)
  })

  it('keeps the bitmap while hidden and asks for a keyframe when re-subscribed', async () => {
    vi.useRealTimers()
    const bmp = fakeBitmap()
    const t = setup({ decode: async () => bmp })
    t.ctl.setSize(600, 400, 1)
    t.ctl.setActive(true)
    t.send(frameBuf(7, 1))
    await tick()
    t.flushRaf()
    t.ctl.setActive(false)
    expect(t.ctl.hasFrame).toBe(true)
    expect(bmp.close).not.toHaveBeenCalled()
    const onOk = vi.fn()
    t.socket.subscribeStream = ((o: StreamSubOpts, cb?: () => void) => {
      onOk.mockImplementation(() => cb?.())
      t.handle.opts = o
      return t.handle as StreamHandle
    }) as StreamSocket['subscribeStream']
    t.ctl.setActive(true)
    onOk()
    expect(t.handle.keyframe).toHaveBeenCalled()
  })

  it('closes the retained bitmap on destroy and replaces it on the next frame', async () => {
    vi.useRealTimers()
    const bitmaps = [fakeBitmap(), fakeBitmap()]
    let i = 0
    const t = setup({ decode: async () => bitmaps[i++] })
    t.ctl.setSize(600, 400, 1)
    t.ctl.setActive(true)
    t.send(frameBuf(7, 1))
    await tick()
    t.flushRaf()
    t.send(frameBuf(7, 2))
    await tick()
    t.flushRaf()
    expect(bitmaps[0].close).toHaveBeenCalled()
    expect(bitmaps[1].close).not.toHaveBeenCalled()
    t.ctl.destroy()
    expect(bitmaps[1].close).toHaveBeenCalled()
  })
})
