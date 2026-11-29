// src/pages/Tasks.tsx
import React, { useEffect } from 'react'
import { useJarvisStore } from '../hooks/useJarvisStore'
import type { Task } from '../services/api'

export default function Tasks() {
  const { tasks, refreshTasks, wsConnected } = useJarvisStore()

  useEffect(() => {
    refreshTasks()
  }, [refreshTasks])

  return (
    <div className="p-6 space-y-4">
      <header className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Tasks</h1>
        <span className={`text-sm ${wsConnected ? 'text-emerald-400' : 'text-gray-500'}`}>
          WS {wsConnected ? 'Connected' : 'Disconnected'}
        </span>
      </header>
      <ul className="space-y-2">
        {tasks.map((t: Task) => (
          <li key={t.task_id} className="card">
            <div className="flex justify-between items-start">
              <div>
                <h3 className="font-medium text-gray-200">{t.title}</h3>
                <p className="text-xs text-gray-500">{new Date(t.created_at).toLocaleString()}</p>
              </div>
              <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                t.status === 'COMPLETED' ? 'bg-emerald-600/30 text-emerald-400' :
                t.status === 'FAILED' ? 'bg-amber-600/30 text-amber-400' :
                t.status === 'RUNNING' ? 'bg-cyan-600/30 text-cyan-400' :
                'bg-gray-700/30 text-gray-400'
              }`}>{t.status}</span>
            </div>
            {/* Output log if present */}
            {t.task_id && (
              <pre className="terminal-output mt-2 whitespace-pre-wrap">{`Loading...`}</pre>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}
