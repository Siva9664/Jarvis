// src/components/TaskHistory.tsx — finished tasks, kept only if the owner wants that ("continue yesterday's project").
import { useCallback, useEffect, useState } from 'react'
import { FinishedTask, NodeSettings, nodeApi } from '../services/node'

const btn = 'px-2 py-1 rounded text-xs font-medium disabled:opacity-50'

export function TaskHistory({ run }: { run: (fn: () => Promise<unknown>) => Promise<void> }) {
  const [settings, setSettings] = useState<NodeSettings | null>(null)
  const [tasks, setTasks] = useState<FinishedTask[]>([])
  const refresh = useCallback(async () => {
    setSettings(await nodeApi.settings())
    setTasks(await nodeApi.history())
  }, [])
  useEffect(() => { refresh().catch(() => undefined) }, [refresh])
  const change = (fn: () => Promise<unknown>) => run(async () => { await fn(); await refresh() })
  const here = Intl.DateTimeFormat().resolvedOptions().timeZone

  if (!settings) return null
  return (
    <section className="card space-y-3">
      <h2 className="text-lg font-semibold">Task history</h2>
      <label className="text-sm flex items-center gap-2">
        <input type="checkbox" checked={settings.task_history}
          onChange={e => { const on = e.target.checked; change(() => nodeApi.changeSettings({ task_history: on, timezone: settings.timezone ?? here })) }} />
        Remember finished tasks on this device, so that “continue yesterday's project” works
      </label>
      {settings.timezone && <p className="text-xs text-gray-400">
        Days are counted in {settings.timezone}.{' '}
        {settings.timezone !== here && <button className={`${btn} bg-gray-700`} onClick={() => change(() => nodeApi.changeSettings({ timezone: here }))}>Use {here}</button>}
      </p>}
      {tasks.slice(0, 20).map(t => (
        <div key={t.id} className="flex items-center gap-2 text-sm">
          <span className="mr-auto">
            <span className={t.state === 'done' ? 'text-emerald-400' : 'text-red-400'}>{t.state === 'done' ? 'done' : 'failed'}</span>{' '}
            {t.project} on {t.device}: {t.task_type.replace(/_/g, ' ')}{' '}
            <span className="text-xs text-gray-500">{new Date(t.finished_at * 1000).toLocaleString(undefined, { timeZone: settings.timezone ?? undefined })}</span>
          </span>
          {([true, false] as const).map(good => (
            <button key={String(good)} aria-pressed={t.feedback?.good === good}
              className={`${btn} ${t.feedback?.good === good ? 'bg-blue-600' : 'bg-gray-700'}`}
              onClick={() => change(() => nodeApi.rateRun(t.run_id, good))}>{good ? 'Good' : 'Not good'}</button>
          ))}
        </div>
      ))}
    </section>
  )
}
