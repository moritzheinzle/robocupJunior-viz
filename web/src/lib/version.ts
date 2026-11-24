/** Frontend build version injected from `web/package.json` at build/test time. */
export const FRONTEND_VERSION: string = typeof __APP_VERSION__ !== 'undefined' ? __APP_VERSION__ : '0.0.0'

/** Returns true when the server and frontend report different semantic versions. */
export function isVersionMismatch(serverVersion: string | undefined): boolean {
  return Boolean(serverVersion && serverVersion !== FRONTEND_VERSION)
}
