import { create } from 'zustand'
import { socket } from './socket'

/** Input messages carry a monotonically increasing `seq`; the frame header echoes the last applied one (key to frame latency). */
type InputMsg = { t: `input.${string}`; [k: string]: unknown }

let seq = 0
const sentAt = new Map<number, number>()
const MAX_PENDING = 128

interface LatencyStore {
  /** Last key (or mouse) to frame latency in ms. */
  last: number | null
  /** Exponential moving average. */
  avg: number | null
}
export const useLatency = create<LatencyStore>(() => ({ last: null, avg: null }))

/** Every measured sample, for the e2e latency spec (`window.__rcjLatency`). */
const samples: number[] = []
if (typeof window !== 'undefined') (window as unknown as { __rcjLatency: number[] }).__rcjLatency = samples

/** Send an `input.*` message with a fresh seq. Returns false when the socket is not open. */
export function sendInput(msg: InputMsg): boolean {
  const s = ++seq
  if (!socket.send({ ...msg, seq: s })) return false
  sentAt.set(s, performance.now())
  if (sentAt.size > MAX_PENDING) sentAt.delete(sentAt.keys().next().value!)
  return true
}

/** Feed `ack_input_seq` of a drawn frame; records the latency of the newest input it covers. */
export function noteFrameAck(ackInputSeq: number, now = performance.now()): void {
  let newest = -1
  for (const s of sentAt.keys()) if (s <= ackInputSeq && s > newest) newest = s
  if (newest < 0) return
  const ms = now - sentAt.get(newest)!
  for (const s of sentAt.keys()) if (s <= ackInputSeq) sentAt.delete(s)
  samples.push(ms)
  if (samples.length > 500) samples.shift()
  const { avg } = useLatency.getState()
  useLatency.setState({ last: ms, avg: avg == null ? ms : avg * 0.8 + ms * 0.2 })
}
