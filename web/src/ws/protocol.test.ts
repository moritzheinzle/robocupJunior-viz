import { describe, expect, it } from 'vitest'
import fixture from './fixtures/frame.json'
import { Codec, Flag, HEADER_SIZE, ProtocolError, parseFrame, parseHeader } from './protocol'

const bytes = (hex: string) => Uint8Array.from(hex.match(/../g)!.map((h) => parseInt(h, 16)))

describe('protocol (bytes from server/streams.py pack_frame_message)', () => {
  const buf = bytes(fixture.hex).buffer as ArrayBuffer

  it('parses the 32-byte header', () => {
    const h = parseHeader(buf)
    expect(h.sid).toBe(fixture.sid)
    expect(h.frameSeq).toBe(fixture.frame_seq)
    expect(h.ackInputSeq).toBe(fixture.ack_input_seq)
    expect(h.codec).toBe(Codec.JPEG)
    expect(h.flags & Flag.KEYFRAME).toBeTruthy()
    expect(h.flags & Flag.FORCED).toBeTruthy()
    expect(h.flags & Flag.META).toBeTruthy()
    expect(h.flags & Flag.PLACEHOLDER).toBe(0)
    expect([h.width, h.height]).toEqual([fixture.width, fixture.height])
    expect(h.serverTimeMs).toBe(fixture.server_time_ms)
  })

  it('splits meta and payload', () => {
    const f = parseFrame(buf)
    expect(f.meta).toEqual(fixture.meta)
    expect(Array.from(f.payload)).toEqual(Array.from(bytes(fixture.payload_hex)))
    expect(buf.byteLength).toBe(HEADER_SIZE + f.header.metaLen + f.header.payloadLen)
  })

  it('rejects short, truncated and foreign messages', () => {
    expect(() => parseHeader(new ArrayBuffer(10))).toThrow(ProtocolError)
    expect(() => parseFrame(buf.slice(0, buf.byteLength - 1))).toThrow(/truncated/)
    const bad = buf.slice(0)
    new Uint8Array(bad)[0] = 9
    expect(() => parseFrame(bad)).toThrow(/version/)
  })
})
