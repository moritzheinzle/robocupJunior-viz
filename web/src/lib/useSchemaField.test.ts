import { describe, expect, it } from 'vitest'
import { resolveField } from './useSchemaField'

describe('resolveField (ranges from the OpenAPI schema)', () => {
  it('reads min/max/step/unit of a number', () => {
    expect(resolveField('arena.drive.manual_speed')).toMatchObject({ kind: 'number', min: 0.05, max: 0.4, step: 0.01, unit: 'm/s', default: 0.18 })
  })

  it('reads integers (step 1) and a flat arena field', () => {
    expect(resolveField('arena.signal.min_frames')).toMatchObject({ kind: 'integer', min: 1, max: 30, step: 1, unit: 'frames' })
    expect(resolveField('arena.sim_speed')).toMatchObject({ min: 1, max: 20, unit: 'x' })
  })

  it('walks through array items', () => {
    expect(resolveField('arena.lighting.lights.2.kelvin')).toMatchObject({ min: 2700, max: 8500, step: 50, unit: 'K' })
  })

  it('resolves enums with labels', () => {
    const f = resolveField('arena.scene.floor')!
    expect(f.kind).toBe('enum')
    expect(f.options).toContainEqual({ value: 'matte_white', label: 'Matte Competition White' })
  })

  it('knows booleans and rejects unknown paths', () => {
    expect(resolveField('arena.lens.circular_mask')?.kind).toBe('boolean')
    expect(resolveField('arena.nope.x')).toBeUndefined()
  })
})
