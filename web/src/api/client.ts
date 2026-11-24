import createClient from 'openapi-fetch'
import { getApiBaseUrl } from '../lib/serverConfig'
import type { paths } from './schema'

/** Typed REST client; types are generated from the server's OpenAPI (`npm run gen:api`). */
export const api = createClient<paths>({
  baseUrl: getApiBaseUrl(),
  credentials: 'include',
  fetch: (req) => globalThis.fetch(req),
})

export type { components, paths } from './schema'
