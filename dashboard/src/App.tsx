// src/App.tsx
import React from 'react'
import { BrowserRouter, NavLink, Routes, Route, Navigate } from 'react-router-dom'
import { desktop } from './services/node'
import Overview from './pages/Overview'
import Devices from './pages/Devices'
import Tasks from './pages/Tasks'
import Chat from './pages/Chat'
import Node from './pages/Node'
import Approvals from './pages/Approvals'
import HubLogin from './components/HubLogin'

const links = [
  ['/node', 'This device'],
  ['/overview', 'Hub overview'],
  ['/devices', 'Hub devices'],
  ['/tasks', 'Hub tasks'],
  ['/approvals', 'Hub approvals'],
  ['/chat', 'Hub chat'],
]

function App() {
  if (desktop) return <Node />
  return (
    <BrowserRouter>
      <nav className="flex overflow-x-auto whitespace-nowrap gap-4 px-6 py-3 border-b border-gray-800 text-sm">
        {links.map(([to, label]) => (
          <NavLink key={to} to={to} className={({ isActive }) => (isActive ? 'text-white font-semibold' : 'text-gray-400')}>
            {label}
          </NavLink>
        ))}
      </nav>
      <Routes>
        {/* Each device runs its own node; the hub pages are an optional compatibility view. */}
        <Route path="/" element={<Navigate to="/node" replace />} />
        <Route path="/node" element={<Node />} />
        <Route element={<HubLogin />}>
          <Route path="/overview" element={<Overview />} />
          <Route path="/devices" element={<Devices />} />
          <Route path="/tasks" element={<Tasks />} />
          <Route path="/approvals" element={<Approvals />} />
          <Route path="/chat" element={<Chat />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}

export default App
