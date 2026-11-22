import { defineConfig } from '@playwright/test'

// One real server for the whole run (see e2e/global-setup.ts); specs read its URL from RCJ_E2E_URL via e2e/fixtures.ts.
export default defineConfig({
  testDir: 'e2e',
  testMatch: '**/*.spec.ts',
  globalSetup: './e2e/global-setup.ts',
  workers: 1,
  fullyParallel: false,
  timeout: 60_000,
  reporter: [['list']],
  use: { viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2, trace: 'off' },
})
