/** Generator form layout. Ranges, steps, units and defaults come from the OpenAPI schema (`GeneratorParams`). */
import { resolveField, type FieldSpec } from '../../lib/useSchemaField'
import type { GeneratorParams } from './types'

export type GenKey = keyof GeneratorParams
export type GenParams = Required<GeneratorParams>
export type GenGroup = 'basic' | 'advanced' | 'victims'

interface GenFieldDef {
  key: GenKey
  label: string
  /** Hidden unless this boolean parameter is on. */
  when?: GenKey
}

export const GEN_SECTIONS: { group: GenGroup; title: string; fields: GenFieldDef[] }[] = [
  {
    group: 'basic',
    title: 'Grid',
    fields: [
      { key: 'width', label: 'Width' },
      { key: 'height', label: 'Height' },
      { key: 'tile_size_mm', label: 'Tile size' },
    ],
  },
  {
    group: 'basic',
    title: 'Topology',
    fields: [
      { key: 'loop_ratio', label: 'Loop ratio' },
      { key: 'corridor_straightness', label: 'Straightness' },
      { key: 'room_openness', label: 'Room openness' },
      { key: 'void_cutouts', label: 'Void cutouts' },
    ],
  },
  {
    group: 'basic',
    title: 'Special tiles',
    fields: [
      { key: 'silver_count', label: 'Checkpoints (silver)' },
      { key: 'blue_count', label: 'Blue (swamp)' },
      { key: 'black_count', label: 'Black (holes)' },
    ],
  },
  {
    group: 'advanced',
    title: 'Dimensions',
    fields: [
      { key: 'wall_height_mm', label: 'Wall height' },
      { key: 'wall_thickness_mm', label: 'Wall thickness' },
      { key: 'ceiling_clearance_mm', label: 'Ceiling clearance' },
    ],
  },
  {
    group: 'advanced',
    title: 'Second floor',
    fields: [
      { key: 'include_upper_floor', label: 'Overpass with ramp' },
      { key: 'use_stairs', label: 'Stairs instead of ramp', when: 'include_upper_floor' },
      { key: 'ramp_speed_bump', label: 'Speed bump on ramp', when: 'include_upper_floor' },
      { key: 'upper_floor_width', label: 'Upper width', when: 'include_upper_floor' },
      { key: 'upper_floor_height', label: 'Upper height', when: 'include_upper_floor' },
      { key: 'upper_floor_elevation_mm', label: 'Upper elevation', when: 'include_upper_floor' },
      { key: 'upper_floor_offset_x', label: 'Upper offset X', when: 'include_upper_floor' },
      { key: 'upper_floor_offset_y', label: 'Upper offset Y', when: 'include_upper_floor' },
      { key: 'ramp_length_tiles', label: 'Ramp length', when: 'include_upper_floor' },
    ],
  },
  {
    group: 'advanced',
    title: 'Features',
    fields: [
      { key: 'hazard_zone_size', label: 'Hazard zone' },
      { key: 'debris_count', label: 'Debris tiles' },
      { key: 'speed_bump_count', label: 'Speed bumps' },
      { key: 'obstacle_count', label: 'Obstacles' },
    ],
  },
  {
    group: 'victims',
    title: 'Smileys',
    fields: [
      { key: 'smiley_harmed', label: 'Harmed (2 kits)' },
      { key: 'smiley_stable', label: 'Stable (1 kit)' },
      { key: 'smiley_unharmed', label: 'Unharmed' },
    ],
  },
  {
    group: 'victims',
    title: 'Cognitive and decoys',
    fields: [
      { key: 'cog_harmed', label: 'Harmed (+2)' },
      { key: 'cog_stable', label: 'Stable (+1)' },
      { key: 'cog_unharmed', label: 'Unharmed (0)' },
      { key: 'fake_decoys', label: 'Fake decoys' },
    ],
  },
  {
    group: 'victims',
    title: 'Placement and variance',
    fields: [
      { key: 'multiple_victims_per_wall', label: 'Several per wall' },
      { key: 'smiley_diameter_mm', label: 'Smiley diameter' },
      { key: 'cog_diameter_mm', label: 'Cognitive diameter' },
      { key: 'smiley_stroke_width', label: 'Smiley stroke' },
      { key: 'victim_protrusion_mm', label: 'Protrusion' },
      { key: 'rotation_max_deg', label: 'Rotation +/-' },
      { key: 'wall_pos_x_min', label: 'Wall X min' },
      { key: 'wall_pos_x_max', label: 'Wall X max' },
      { key: 'wall_pos_y_min', label: 'Wall Y min' },
      { key: 'wall_pos_y_max', label: 'Wall Y max' },
      { key: 'allow_color_variance', label: 'Colour and ring variance' },
    ],
  },
]

const specs = new Map<GenKey, FieldSpec | undefined>()
export function genSpec(key: GenKey): FieldSpec | undefined {
  if (!specs.has(key)) specs.set(key, resolveField(key, 'GeneratorParams'))
  return specs.get(key)
}

/** Schema defaults of every parameter (random seed excluded: callers may roll one). */
export function defaultParams(): GenParams {
  const out: Record<string, unknown> = {}
  for (const sec of GEN_SECTIONS) for (const f of sec.fields) out[f.key] = genSpec(f.key)?.default
  out.seed = genSpec('seed')?.default ?? 42
  return out as unknown as GenParams
}

/** A fresh random seed (the old panel rolled 1..99999). */
export const randomSeed = (): number => 1 + Math.floor(Math.random() * 99998)
