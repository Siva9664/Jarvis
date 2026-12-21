import { useCallback, useEffect, useState } from 'react'
import { nodeApi, type ModelSetup as Setup } from '../services/node'

const gb = (bytes: number) => `${(bytes / 1e9).toFixed(1)} GB`
const words = (work: string[]) => work.map(w => w.replace(/_/g, ' ')).join(', ') || 'nothing yet'

/** First-run setup: the model that suits this device, its size, the download and the quick check. */
export default function ModelSetup() {
  const [setup, setSetup] = useState<Setup | null>(null)
  const [error, setError] = useState('')
  const load = useCallback(() => nodeApi.modelSetup().then(setSetup).catch(e => setError((e as Error).message)), [])
  const job = setup?.job
  const busy = job?.state === 'downloading' || job?.state === 'checking'

  useEffect(() => {
    void load()
    const timer = setInterval(load, busy ? 1000 : 15000)
    return () => clearInterval(timer)
  }, [load, busy])

  const start = async (model: string, size: number, installed: boolean) => {
    if (!installed && !window.confirm(`Download ${model} (${gb(size)}) to this device and check it?`)) return
    setError('')
    try { await nodeApi.setUpModel(model); await load() } catch (e) { setError((e as Error).message) }
  }

  if (!setup) return <p className="text-sm text-gray-500">{error || 'Looking at this device…'}</p>
  return (
    <div className="space-y-3 text-sm">
      {!setup.runtime.kind
        ? <p className="text-amber-400">Nothing on this device can run models yet. {setup.runtime.help}</p>
        : <p>This device: <b>{setup.profile}</b> <span className="text-gray-400">({setup.about}) · models run with {setup.runtime.name}</span></p>}
      {setup.offers.map(o => (
        <div key={o.model} className="flex flex-wrap items-center justify-between gap-2">
          <span>{o.model} <span className="text-xs text-gray-400">{o.about}<br />
            {o.checked ? `Used for: ${words(o.passed)}` : o.installed ? 'Installed, not checked yet, so not used' : `${gb(o.size_bytes)} to download`}</span></span>
          {!o.checked && setup.runtime.kind && (
            <button className="btn-secondary" disabled={busy} onClick={() => start(o.model, o.size_bytes, !!o.installed)}>
              {o.installed ? 'Check (up to 5 minutes)' : `Download ${gb(o.size_bytes)}`}
            </button>
          )}
        </div>
      ))}
      {Object.entries(setup.others_checked).map(([model, work]) => (
        <p key={model} className="text-xs text-gray-400">{model.replace(/^(ollama|gguf):/, '').split('/').pop()}: used for {words(work)}</p>
      ))}
      {setup.try_smaller.map(o => (
        <div key={o.model} className="flex flex-wrap items-center justify-between gap-2 text-amber-400">
          <span>Not everything works here ({setup.shortfall}). A smaller model may: {o.model}</span>
          <button className="btn-secondary" disabled={busy} onClick={() => start(o.model, o.size_bytes, false)}>Download {gb(o.size_bytes)}</button>
        </div>
      ))}
      {job && busy && (
        <div role="status">
          <p>{job.state === 'downloading' ? `Downloading ${job.model}: ${gb(job.done)} of ${gb(job.total)}` : `Checking ${job.model}: ${job.done} of ${job.total || 30} tasks`}</p>
          <progress className="w-full" value={job.done} max={job.total || 1} />
          {job.state === 'downloading' && <button className="btn-secondary" onClick={() => nodeApi.cancelModelSetup().then(load)}>Stop; continue later</button>}
        </div>
      )}
      {job?.state === 'failed' && <p className="text-red-400">{job.model}: {job.error}</p>}
      {job?.state === 'done' && <p className="text-emerald-400">{job.model} is ready. Used for: {words(job.passed || [])}</p>}
      {error && <p className="text-red-400">{error}</p>}
    </div>
  )
}
