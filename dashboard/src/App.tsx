// src/App.tsx
import React from 'react'
import { BrowserRouter, Routes, Route, Navigate, NavLink } from 'react-router-dom'
import AuthGate, { useAuth } from './auth/AuthGate'
import Overview from './pages/Overview'
import Devices from './pages/Devices'
import Tasks from './pages/Tasks'
import Chat from './pages/Chat'

function TopBar() {
  const { username, logout } = useAuth()
  const link = ({ isActive }: { isActive: boolean }) => (isActive ? 'text-cyan-400' : 'text-gray-400 hover:text-gray-200')
  return (
    <nav className="flex items-center gap-4 px-6 py-3 border-b border-gray-800 text-sm">
      <NavLink to="/overview" className={link}>Overview</NavLink>
      <NavLink to="/devices" className={link}>Devices</NavLink>
      <NavLink to="/tasks" className={link}>Tasks</NavLink>
      <NavLink to="/chat" className={link}>Chat</NavLink>
      <span className="ml-auto text-gray-500">{username}</span>
      <button className="text-gray-300 hover:text-white" onClick={() => void logout()}>Sign out</button>
    </nav>
  )
}

function App() {
  return (
    <BrowserRouter>
      <AuthGate>
        <TopBar />
        <Routes>
          <Route path="/" element={<Navigate to="/overview" replace />} />
          <Route path="/overview" element={<Overview />} />
          <Route path="/devices" element={<Devices />} />
          <Route path="/tasks" element={<Tasks />} />
          <Route path="/chat" element={<Chat />} />
        </Routes>
      </AuthGate>
    </BrowserRouter>
  )
}

export default App
