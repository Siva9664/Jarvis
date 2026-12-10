// src/pages/Tasks.tsx
import React, { useEffect, useState } from 'react'
import { useJarvisStore } from '../hooks/useJarvisStore'
import type { Task } from '../services/api'
import { canStop, statusLabel, statusStyle } from '../services/taskStatus'

function StopButton({ task, onStop }: { task: Task; onStop: (id: string) => Promise<unknown> }) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  if (!canStop(task.status) && !pending) return null

  async function stop() {
    if (pending) return // one request at a time
    setPending(true)
    setError(null)
    try {
      await onStop(task.task_id)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Stop request failed.')
    } finally {
      setPending(false)
    }
  }

  const retry = task.status === 'CANCEL_UNCONFIRMED'
  return (
    <div className="mt-3">
      <button
        type="button"
        onClick={() => void stop()}
        disabled={pending}
        aria-busy={pending}
        className="w-full sm:w-auto min-h-[44px] px-5 rounded-lg bg-red-600 active:bg-red-700 text-white font-semibold disabled:opacity-50"
      >
        {pending ? 'Sending stop…' : retry ? 'Retry stop' : 'Stop'}
      </button>
      {error && <p className="mt-1 text-xs text-red-400" role="alert">{error}</p>}
    </div>
  )
}

export default function Tasks() {
  const { tasks, refreshTasks, wsConnected, taskLogs, cancelTask } = useJarvisStore()

  useEffect(() => {
    refreshTasks()
  }, [refreshTasks])

  return (
    <div className="p-4 sm:p-6 space-y-4">
      <header className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Tasks</h1>
        <span className={`text-sm ${wsConnected ? 'text-emerald-400' : 'text-gray-500'}`}>
          WS {wsConnected ? 'Connected' : 'Disconnected'}
        </span>
      </header>
      <ul className="space-y-2">
        {tasks.map((t: Task) => (
          <li key={t.task_id} className="card" data-task-id={t.task_id}>
            <div className="flex justify-between items-start gap-3">
              <div className="min-w-0">
                <h3 className="font-medium text-gray-200 break-words">{t.title}</h3>
                <p className="text-xs text-gray-500">
                  {new Date(t.created_at).toLocaleString()}
                  {t.assigned_device_id ? ` · ${t.assigned_device_id}` : ''}
                </p>
              </div>
              <span
                data-testid="task-status"
                className={`shrink-0 px-2 py-0.5 rounded text-xs font-medium ${statusStyle(t.status)}`}
              >
                {statusLabel(t.status)}
              </span>
            </div>
            {t.cancel_detail && (t.cancel_requested_at || t.status === 'CANCELLED') && (
              <p className="mt-2 text-xs text-gray-400" data-testid="task-stop-detail">{t.cancel_detail}</p>
            )}
            <StopButton task={t} onStop={cancelTask} />
            {taskLogs[t.task_id] && (
              <pre className="terminal-output mt-2 whitespace-pre-wrap max-h-48 overflow-auto">{taskLogs[t.task_id]}</pre>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}
