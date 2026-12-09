// Shows the login screen until the hub confirms an owner session, then the app.
// The URL is never changed for sign-in, so after login the page the user asked
// for (e.g. /tasks) renders as-is. Signing out or losing the session unmounts the
// whole app, which drops every piece of private dashboard state held in hooks.
import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { auth, setUnauthorizedHandler } from '../services/api'
import Login from '../pages/Login'

type Status = 'checking' | 'signedOut' | 'signedIn' | 'unreachable'

interface AuthState {
  username: string | null
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthState>({ username: null, logout: async () => {} })
export const useAuth = () => useContext(AuthContext)

export default function AuthGate({ children }: { children: React.ReactNode }) {
  const [status, setStatus] = useState<Status>('checking')
  const [username, setUsername] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const statusRef = useRef<Status>('checking')
  statusRef.current = status
  // While the owner signs out on purpose, the hub's 4401 close is expected, not "session ended".
  const loggingOut = useRef(false)

  const check = useCallback(async () => {
    setStatus('checking')
    try {
      const session = await auth.session()
      setUsername(session?.username ?? null)
      setStatus(session ? 'signedIn' : 'signedOut')
    } catch {
      setStatus('unreachable')
    }
  }, [])

  useEffect(() => {
    void check()
  }, [check])

  // Any 401 from the API or a 4401 close on the live socket lands here.
  useEffect(() => {
    setUnauthorizedHandler(() => {
      if (loggingOut.current || statusRef.current !== 'signedIn') return
      statusRef.current = 'signedOut'
      setUsername(null)
      setNotice('Your session ended. Please sign in again.')
      setStatus('signedOut')
    })
    return () => setUnauthorizedHandler(null)
  }, [])

  const logout = useCallback(async () => {
    loggingOut.current = true
    try {
      await auth.logout()
    } finally {
      // Update the ref now: the socket's 4401 close can arrive before React re-renders.
      statusRef.current = 'signedOut'
      setUsername(null)
      setNotice('Signed out.')
      setStatus('signedOut')
      loggingOut.current = false
    }
  }, [])

  if (status === 'checking') {
    return <div className="min-h-screen flex items-center justify-center text-gray-400">Checking session…</div>
  }
  if (status === 'unreachable') {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center gap-3 text-gray-300">
        <p>Can't reach the JARVIS hub.</p>
        <button className="px-4 py-2 rounded bg-cyan-600 text-white" onClick={() => void check()}>Retry</button>
      </div>
    )
  }
  if (status === 'signedOut') {
    return (
      <Login
        notice={notice}
        onSignedIn={(name) => {
          setNotice(null)
          setUsername(name)
          setStatus('signedIn')
        }}
      />
    )
  }
  return <AuthContext.Provider value={{ username, logout }}>{children}</AuthContext.Provider>
}
