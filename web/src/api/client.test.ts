import { expect, test } from 'vitest'
import { api } from './client'
import type { components } from './schema'

test('client exposes typed verbs and WS unions are generated', () => {
  expect(typeof api.GET).toBe('function')
  const msg: components['schemas']['PingMsg'] = { t: 'ping' }
  expect(msg.t).toBe('ping')
})
