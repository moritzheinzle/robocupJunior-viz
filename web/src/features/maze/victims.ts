/** Victim kinds of the editor, cognitive ring values and the victim factory. */
import { cognitiveRings, smileyDefaults } from '../../ds/data-colors'
import type { Side, VictimDoc } from './types'

export type VictimKind = 'happy' | 'sad' | 'neutral' | 'cognitive' | 'fake'
export const VICTIM_KINDS: { value: VictimKind; label: string }[] = [
  { value: 'happy', label: 'Happy' },
  { value: 'sad', label: 'Sad' },
  { value: 'neutral', label: 'Neutral' },
  { value: 'cognitive', label: 'Cognitive' },
  { value: 'fake', label: 'Fake' },
]

export type RingValue = -2 | -1 | 0 | 1 | 2
export const RING_VALUES: RingValue[] = [-2, -1, 0, 1, 2]
export const RING_NAMES: Record<RingValue, string> = { '-2': 'Black', '-1': 'Red', '0': 'Yellow', '1': 'Green', '2': 'Blue' }
export const MAX_RINGS = 5
export const DEFAULT_RINGS: RingValue[] = [2, 1, 0, -1, 0]
const DECOY_RINGS: RingValue[] = [-2, -1, -1, 0, 0]

export const ringHex = (v: RingValue): string => cognitiveRings[String(v) as keyof typeof cognitiveRings]
export const ringSum = (rings: readonly number[]): number => rings.reduce((a, b) => a + b, 0)

export type CognitiveState = 'harmed' | 'stable' | 'unharmed' | 'fake'
/** Rule: the ring values add up to 2 (harmed), 1 (stable) or 0 (unharmed); any other sum is a decoy. */
export const ringState = (sum: number): CognitiveState => (sum === 2 ? 'harmed' : sum === 1 ? 'stable' : sum === 0 ? 'unharmed' : 'fake')

const HEX_TO_RING = new Map<string, RingValue>(RING_VALUES.map((v) => [ringHex(v), v]))
/** Ring values of a victim's hex colours (unknown colours count as yellow, 0). */
export const ringsFromHex = (hex: string[]): RingValue[] => hex.map((h) => HEX_TO_RING.get(h.toLowerCase()) ?? 0)

export interface VictimTemplate {
  kind: VictimKind
  /** Cognitive ring values, outer to inner. */
  rings: RingValue[]
}

export const victimLabel = (v: Pick<VictimDoc, 'category' | 'subtype'>): string =>
  v.category === 'smiley' ? `Smiley ${v.subtype}` : v.subtype.startsWith('fake') ? 'Fake decoy' : `Cognitive ${v.subtype}`

/** Palette key (`victimTypes`) a victim is drawn with. */
export const victimColorKey = (v: Pick<VictimDoc, 'category' | 'subtype'>): 'happy' | 'sad' | 'neutral' | 'cognitive' | 'fake' => {
  if (v.subtype.startsWith('fake')) return 'fake'
  if (v.category === 'cognitive') return 'cognitive'
  return v.subtype === 'sad' ? 'sad' : v.subtype === 'neutral' ? 'neutral' : 'happy'
}

export function makeVictim(
  id: string,
  at: { level: number; col: number; row: number; side: Side; x: number },
  tpl: VictimTemplate,
): VictimDoc {
  const base = {
    id, level: at.level, col: at.col, row: at.row, side: at.side,
    offset_y_mm: 0, rotation_deg: 0, scale: 1, protrusion_mm: 1.2,
    style: { ...smileyDefaults, stroke_width: 5, eye_shape: 'oval' as const },
  }
  if (tpl.kind === 'happy' || tpl.kind === 'sad' || tpl.kind === 'neutral') {
    return { ...base, category: 'smiley', subtype: tpl.kind, wall_pos: { x: at.x, y: 0.65 }, diameter_mm: 40, rings: [] }
  }
  const rings = tpl.kind === 'fake' ? DECOY_RINGS : tpl.rings
  return {
    ...base,
    category: 'cognitive',
    subtype: tpl.kind === 'fake' ? 'fake_decoy' : ringState(ringSum(rings)),
    wall_pos: { x: at.x, y: 0.68 },
    diameter_mm: 50,
    rings: rings.map(ringHex),
  }
}
