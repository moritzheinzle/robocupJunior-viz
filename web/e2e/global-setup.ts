import { startServer } from './server.ts'

export default async function globalSetup(): Promise<() => Promise<void>> {
  const server = await startServer()
  process.env.RCJ_E2E_URL = server.url
  return server.stop
}
