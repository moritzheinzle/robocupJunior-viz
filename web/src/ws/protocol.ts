/** Binary frame messages (docs/WEB_MIGRATION_PLAN.md section 1.5): 32-byte little-endian header, then meta JSON, then payload. */

export const HEADER_SIZE = 32
export const HEADER_VERSION = 1
export const MSG_FRAME = 1

export const Codec = { JPEG: 1, PNG: 2, H264: 3, RAW: 4 } as const
export const Flag = { KEYFRAME: 1, FORCED: 2, META: 4, PLACEHOLDER: 8 } as const

export interface FrameHeader {
  version: number
  msgType: number
  sid: number
  frameSeq: number
  /** Last input seq of this client that the server had applied when it sent the frame. */
  ackInputSeq: number
  codec: number
  flags: number
  width: number
  height: number
  metaLen: number
  payloadLen: number
  serverTimeMs: number
}

export interface Frame {
  header: FrameHeader
  /** Parsed per-frame meta (detections, ROIs, ...), or null when the frame has none. */
  meta: unknown
  /** Encoded image bytes (a view into the received buffer, not a copy). */
  payload: Uint8Array<ArrayBuffer>
}

export class ProtocolError extends Error {}

export function parseHeader(buf: ArrayBuffer): FrameHeader {
  const dv = new DataView(buf)
  if (dv.byteLength < HEADER_SIZE) throw new ProtocolError(`frame header needs ${HEADER_SIZE} bytes, got ${dv.byteLength}`)
  const header: FrameHeader = {
    version: dv.getUint8(0),
    msgType: dv.getUint8(1),
    sid: dv.getUint16(2, true),
    frameSeq: dv.getUint32(4, true),
    ackInputSeq: dv.getUint32(8, true),
    codec: dv.getUint8(12),
    flags: dv.getUint8(13),
    width: dv.getUint16(14, true),
    height: dv.getUint16(16, true),
    metaLen: dv.getUint16(18, true),
    payloadLen: dv.getUint32(20, true),
    serverTimeMs: dv.getFloat64(24, true),
  }
  if (header.version !== HEADER_VERSION) throw new ProtocolError(`unsupported protocol version ${header.version}`)
  return header
}

export function parseFrame(buf: ArrayBuffer): Frame {
  const header = parseHeader(buf)
  if (header.msgType !== MSG_FRAME) throw new ProtocolError(`unknown message type ${header.msgType}`)
  const end = HEADER_SIZE + header.metaLen + header.payloadLen
  if (buf.byteLength < end) throw new ProtocolError(`truncated frame: ${buf.byteLength} < ${end}`)
  let meta: unknown = null
  if (header.metaLen > 0) {
    try {
      meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, HEADER_SIZE, header.metaLen)))
    } catch {
      meta = null
    }
  }
  return { header, meta, payload: new Uint8Array(buf, HEADER_SIZE + header.metaLen, header.payloadLen) }
}

export const mimeForCodec = (codec: number): string | null =>
  codec === Codec.JPEG ? 'image/jpeg' : codec === Codec.PNG ? 'image/png' : null
