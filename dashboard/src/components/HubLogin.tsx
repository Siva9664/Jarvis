// src/components/HubLogin.tsx — the hub pages need the owner's login; shows them once there is a token.
import React, { useEffect, useState } from 'react'
import { Outlet } from 'react-router-dom'
import { api, hubToken } from '../services/api'

export default function HubLogin() {
  const [token, setToken] = useState(hubToken.get())
  const [secret, setSecret] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => hubToken.onChange(() => setToken(hubToken.get())), [])

  if (token) return <Outlet />

  const login = async (e: React.FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      await api.login(secret)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setSecret('')
      setBusy(false)
    }
  }

  return (
    <form className="p-6 max-w-md space-y-3" onSubmit={login}>
      <h1 className="text-2xl font-bold">Log in to the hub</h1>
      <label className="block text-sm text-gray-400" htmlFor="secret">
        Cluster secret (<code>JARVIS_CLUSTER_SECRET</code> on the hub). It is not stored here.
      </label>
      <input id="secret" type="password" autoComplete="off" value={secret} onChange={e => setSecret(e.target.value)}
        className="w-full bg-gray-900 border border-gray-700 rounded px-2 py-1 text-sm" />
      <button className="px-3 py-1 rounded text-sm bg-blue-600 disabled:opacity-40" disabled={busy || !secret}>Log in</button>
      {error && <p className="text-sm text-red-400">{error}</p>}
    </form>
  )
}
