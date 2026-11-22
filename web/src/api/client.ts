import createClient from 'openapi-fetch'
import type { paths } from './schema'

/** Typed REST client; types are generated from the server's OpenAPI (`npm run gen:api`). */
export const api = createClient<paths>({ baseUrl: '' })

export type { components, paths } from './schema'
