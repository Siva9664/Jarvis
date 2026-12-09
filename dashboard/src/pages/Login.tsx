// Owner sign-in. Credentials go only in the POST body; nothing is stored in the browser.
import React, { useState } from 'react'
import { auth } from '../services/api'

export default function Login({ notice, onSignedIn }: { notice: string | null; onSignedIn: (username: string) => void }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const session = await auth.login(username, password)
      setPassword('')
      onSignedIn(session.username)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign-in failed.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center p-4">
      <form onSubmit={submit} className="w-full max-w-sm space-y-4 p-6 rounded-xl border border-gray-800 bg-gray-900" autoComplete="on">
        <h1 className="text-xl font-bold">Sign in to JARVIS</h1>
        {notice && <p className="text-sm text-gray-400" role="status">{notice}</p>}
        <label className="block text-sm">
          <span className="text-gray-400">Username</span>
          <input
            className="mt-1 w-full rounded bg-gray-800 border border-gray-700 px-3 py-2"
            name="username" autoComplete="username" autoCapitalize="none" required
            value={username} onChange={e => setUsername(e.target.value)}
          />
        </label>
        <label className="block text-sm">
          <span className="text-gray-400">Password</span>
          <input
            className="mt-1 w-full rounded bg-gray-800 border border-gray-700 px-3 py-2"
            name="password" type="password" autoComplete="current-password" required
            value={password} onChange={e => setPassword(e.target.value)}
          />
        </label>
        {error && <p className="text-sm text-red-400" role="alert">{error}</p>}
        <button type="submit" disabled={busy} className="w-full py-2 rounded bg-cyan-600 text-white disabled:opacity-50">
          {busy ? 'Signing in…' : 'Sign in'}
        </button>
      </form>
    </div>
  )
}
