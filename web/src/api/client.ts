import createClient from 'openapi-fetch'
import type { paths } from './schema'

/** Typed REST client; types are generated from the server's OpenAPI (`npm run gen:api`). */
export const api = createClient<paths>({ baseUrl: typeof location === 'undefined' ? '' : location.origin, fetch: (req) => globalThis.fetch(req) })

export type { components, paths } from './schema'
