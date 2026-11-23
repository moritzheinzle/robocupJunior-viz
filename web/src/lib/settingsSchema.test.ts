import { describe, expect, it } from 'vitest'
import spec from '../api/openapi.json'
import slice from '../api/settingsSchema.json'
import { slice as sliceSchemas } from '../../scripts/slice-schema.mjs'

describe('settingsSchema.json', () => {
  it('is the current slice of openapi.json (run npm run gen:api)', () => {
    expect(slice.schemas).toEqual(sliceSchemas(spec.components.schemas))
  })
})
