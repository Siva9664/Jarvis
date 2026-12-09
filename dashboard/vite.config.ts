import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  // Where the dev server forwards API and socket traffic (the hub stays on loopback).
  const hub = loadEnv(mode, '.', 'JARVIS_').JARVIS_HUB_DEV_URL || 'http://localhost:8000'
  return {
    plugins: [react()],
    server: {
      port: 3000,
      // Same origin in the browser: the session cookie and the hub's Origin check
      // behave exactly as in production.
      proxy: {
        '/api': hub,
        '/auth': hub,
        '/health': hub,
        '/ws': { target: hub.replace(/^http/, 'ws'), ws: true },
      },
    },
  }
})
