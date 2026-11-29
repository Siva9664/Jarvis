// src/pages/Overview.tsx
import React, { useEffect } from 'react'
import { useJarvisStore } from '../hooks/useJarvisStore'
import DeviceCard from '../components/DeviceCard'
import { Task } from '../services/api'

export default function Overview() {
  const {
    devices, tasks, refreshDevices, refreshTasks, wsConnected, taskLogs,
  } = useJarvisStore()

  useEffect(() => {
    const interval = setInterval(() => {
      refreshDevices()
      refreshTasks()
    }, 15000)
    return () => clearInterval(interval)
  }, [refreshDevices, refreshTasks])

  const recentTasks = tasks.slice(0, 5)

  return (
    <div className="p-6 space-y-6">
      <header className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">JARVIS Overview</h1>
        <span className={`text-sm ${wsConnected ? 'text-emerald-400' : 'text-gray-500'}`}>WebSocket {wsConnected ? 'Connected' : 'Disconnected'}</span>
      </header>

      {/* Devices Grid */}
      <section>
        <h2 className="text-xl font-semibold mb-4">Devices</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {devices.map(d => (
            <DeviceCard key={d.device_id} device={d} />
          ))}
        </div>
      </section>

      {/* Recent Tasks */}
      <section>
        <h2 className="text-xl font-semibold mb-4">Recent Tasks</h2>
        <div className="space-y-2">
          {recentTasks.map((t: Task) => (
            <div key={t.task_id} className="card">
              <div className="flex justify-between items-center">
                <div>
                  <h3 className="font-medium text-gray-200">{t.title}</h3>
                  <p className="text-xs text-gray-500">{new Date(t.created_at).toLocaleString()}</p>
                </div>
                <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                  t.status === 'COMPLETED' ? 'bg-emerald-600/30 text-emerald-400' :
                  t.status === 'FAILED' ? 'bg-amber-600/30 text-amber-400' :
                  'bg-gray-700/30 text-gray-400'
                }`}>{t.status}</span>
              </div>
              {taskLogs[t.task_id] && (
                <pre className="terminal-output mt-2">{taskLogs[t.task_id]}</pre>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
