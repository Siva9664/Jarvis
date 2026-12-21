import { useCallback, useEffect, useState } from 'react'
import { nodeApi, type Peer, type ProjectRules, type RunApproval } from '../services/node'

const field = 'w-full rounded border border-gray-700 bg-gray-900 px-3 py-2 text-sm'
const action = 'rounded bg-blue-600 px-3 py-2 text-sm font-medium disabled:opacity-50'
const secondary = 'rounded bg-gray-700 px-3 py-1 text-sm disabled:opacity-50'

export function LocalProjects() {
  const [path, setPath] = useState('')
  const [projects, setProjects] = useState<Record<string, string> | null>(null)
  const [policy, setPolicy] = useState<Awaited<ReturnType<typeof nodeApi.policy>> | null>(null)
  const [selected, select] = useState('')
  const [pin, setPin] = useState('')
  const [pending, setPending] = useState(false)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')

  const reload = useCallback(async () => {
    const [all, rules] = await Promise.all([nodeApi.projects(), nodeApi.policy()])
    setProjects(all)
    setPolicy(rules)
  }, [])

  const refresh = useCallback(async () => {
    setError('')
    setNotice('')
    setPin('')
    select('')
    setPending(true)
    try { await reload() }
    catch (e) { setError((e as Error).message) }
    finally { setPending(false) }
  }, [reload])

  useEffect(() => { void refresh() }, [refresh])

  async function save(allow: boolean) {
    setPending(true)
    setNotice('')
    setError('')
    setPin('')
    try {
      if (allow) {
        const result = await nodeApi.allowProject(selected, pin)
        if (!result.projects.includes(selected)) throw new Error('Project permission was not confirmed. Refresh the list.')
        setNotice('Updated test permissions for ' + selected)
        select('')
      } else {
        const result = await nodeApi.addProject(path.trim())
        setNotice('Registered ' + result.name + '. Test permissions are unchanged.')
        setPath('')
      }
      await reload()
    } catch (e) { setError((e as Error).message) }
    finally { setPending(false) }
  }

  return (
    <section className="card space-y-3 text-sm">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold">Projects on this device</h2>
        <button className={secondary} disabled={pending} onClick={refresh}>Refresh</button>
      </div>
      <p className="text-gray-400">Register one local project folder at a time. Registration does not grant permission to run tests.</p>
      <form className="flex flex-wrap gap-2" onSubmit={e => { e.preventDefault(); void save(false) }}>
        <input className={field + ' min-w-0 flex-1'} aria-label="Local project folder" placeholder="~/Projects/my-app"
          disabled={pending} value={path} onChange={e => setPath(e.target.value)} />
        <button className={action} disabled={pending || !path.trim()}>Register folder</button>
      </form>
      {error && <p role="alert" className="text-amber-400">{error}</p>}
      {notice && <p role="status" className="break-all text-emerald-400">{notice}</p>}
      {projects && !Object.keys(projects).length && <p className="text-gray-400">No projects registered yet.</p>}
      {projects && Object.entries(projects).map(([name, folder]) => (
        <div key={folder} className="space-y-2 border-t border-gray-700 pt-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0 break-all"><strong>{name}</strong><div className="text-xs text-gray-400">{folder}</div></div>
            {policy?.projects.includes(folder)
              ? <span className="text-emerald-400">Listed for trusted tests</span>
              : <button className={secondary} disabled={pending || !policy?.pin_set}
                  onClick={() => { setPin(''); select(folder); setError(''); setNotice('') }}>Review test access</button>}
          </div>
          {selected === folder && <form className="space-y-2 rounded border border-amber-700 p-3"
            onSubmit={e => { e.preventDefault(); void save(true) }}>
            <p className="text-amber-300">Allow matching test commands in this folder and its subfolders without asking each time.
              Tests can execute code. Only allow projects you trust.</p>
            <input aria-label="Owner PIN for test access" className={field} type="password" autoComplete="off"
              placeholder="Owner PIN" value={pin} onChange={e => setPin(e.target.value)} disabled={pending} />
            <div className="flex gap-2">
              <button disabled={pending || !pin} className={action}>Allow trusted tests</button>
              <button type="button" disabled={pending} className={secondary} onClick={() => { setPin(''); select('') }}>Cancel</button>
            </div>
          </form>}
        </div>
      ))}
      {projects && !!Object.keys(projects).length && <ProjectIsolation key={Object.keys(projects).join()} pinSet={!!policy?.pin_set} />}
      {policy && !policy.pin_set && <p className="text-xs text-gray-400">To enable trusted tests, set an owner PIN and refresh this list.</p>}
    </section>
  )
}

/** How project commands are kept apart from the rest of this device, and what the owner allows each project. */
function ProjectIsolation({ pinSet }: { pinSet: boolean }) {
  const [state, setState] = useState<Awaited<ReturnType<typeof nodeApi.projectRules>> | null>(null)
  const [editing, setEditing] = useState('')
  const [rules, setRules] = useState<ProjectRules>({ network_in_tests: false, memory_mb: null })
  const [pin, setPin] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')

  const load = useCallback(() => nodeApi.projectRules().then(setState, e => setError((e as Error).message)), [])
  useEffect(() => { void load() }, [load])

  async function save() {
    setPending(true)
    setError('')
    try {
      await nodeApi.setProjectRules(editing, rules, pin)
      setEditing('')
      await load()
    } catch (e) { setError((e as Error).message) }
    finally { setPin(''); setPending(false) }
  }

  if (!state) return error ? <p role="alert" className="text-amber-400">{error}</p> : null
  return (
    <div className="space-y-2 border-t border-gray-700 pt-3">
      <h3 className="font-semibold">Isolation of project commands</h3>
      {state.isolated
        ? <p className="text-gray-400">Tests and apps can change only their own project folder and cannot see your other files.</p>
        : <p role="alert" className="text-amber-400">Project commands run without isolation on this device: {state.why_not}.
            They could read and change your other files.</p>}
      {Object.entries(state.projects).map(([name, now]) => (
        <div key={name} className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span>{name}: network in tests {now.network_in_tests ? 'allowed' : 'off'}, memory {now.memory_mb ? `${now.memory_mb} MB` : 'automatic'}</span>
            <button className={secondary} disabled={pending || !pinSet}
              onClick={() => { setEditing(name); setRules(now); setPin(''); setError('') }}>Change</button>
          </div>
          {editing === name && <form className="space-y-2 rounded border border-amber-700 p-3"
            onSubmit={e => { e.preventDefault(); void save() }}>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={rules.network_in_tests} disabled={pending}
                onChange={e => setRules({ ...rules, network_in_tests: e.target.checked })} />
              Tests of this project may use the network
            </label>
            <input aria-label="Memory limit in MB" className={field} type="number" min={128} placeholder="Memory limit in MB (empty: automatic)"
              value={rules.memory_mb ?? ''} disabled={pending}
              onChange={e => setRules({ ...rules, memory_mb: e.target.value ? Number(e.target.value) : null })} />
            <input aria-label="Owner PIN for project rules" className={field} type="password" autoComplete="off" placeholder="Owner PIN"
              value={pin} onChange={e => setPin(e.target.value)} disabled={pending} />
            <div className="flex gap-2">
              <button className={action} disabled={pending || !pin}>Save</button>
              <button type="button" className={secondary} disabled={pending} onClick={() => { setPin(''); setEditing('') }}>Cancel</button>
            </div>
          </form>}
        </div>
      ))}
      {error && <p role="alert" className="text-amber-400">{error}</p>}
    </div>
  )
}

const scopeLabels: Record<string, string> = {
  status: 'View status and project capabilities', chat: 'Ask this model questions',
  delegate: 'Send task requests', memory_read: 'Read shared memories', memory_write: 'Send shared memories',
  files_read: 'Read files', files_write: 'Change files', shell: 'Run commands and project tests',
  screen_input: 'Control the screen', approve: 'Answer approvals and issue emergency stops',
  admin: 'Administrator · includes all permissions',
}

const keyOf = (values: string[]) => [...values].sort().join(', ')

export function PeerPermissions({ peer, refresh }: { peer: Peer; refresh: () => Promise<void> }) {
  const [draft, setDraft] = useState<string[] | null>(null)
  const [initial, setInitial] = useState('')
  const [confirmed, setConfirmed] = useState(false)
  const [saving, setSaving] = useState(false)
  const [message, setMessage] = useState('')
  if (peer.revoked) return null
  const current = keyOf(peer.scopes)
  if (!draft) return <div className="flex flex-wrap items-center gap-2">
    <button className={secondary} onClick={() => {
      setInitial(current); setDraft(peer.scopes); setConfirmed(false); setMessage('')
    }}>Edit permissions</button>
    {message && <span role="status" className="text-xs text-emerald-400">{message}</span>}
  </div>

  const changedElsewhere = initial !== current
  const desired = keyOf(draft)
  async function save(scopes: string[]) {
    setSaving(true)
    setMessage('')
    try {
      const result = await nodeApi.setScopes(peer.device_id, scopes)
      if (!result.updated) throw new Error('Device no longer available. Refresh the device list.')
      const saved = (await nodeApi.peers()).find(p => p.device_id === peer.device_id && !p.revoked)
      if (!saved || keyOf(saved.scopes) !== desired) throw new Error('Could not confirm the new permissions. Reopen to review.')
      setDraft(null)
      setMessage('Permissions saved')
    } catch (e) { setMessage((e as Error).message) }
    finally { await refresh(); setSaving(false) }
  }
  return <div className="space-y-3 rounded border border-gray-700 p-3 text-sm">
    <p>What <strong>{peer.name}</strong> may request on this device</p>
    <fieldset disabled={saving || changedElsewhere} className="grid gap-2 sm:grid-cols-2">
      {Array.from(new Set([...Object.keys(scopeLabels), ...peer.scopes])).map(scope =>
        <label key={scope} className="flex items-start gap-2">
          <input className="mt-1" type="checkbox" checked={draft.includes(scope)} onChange={e => {
            setDraft(e.target.checked ? [...draft, scope] : draft.filter(v => v !== scope))
            setConfirmed(false)
          }} />
          <span>{scopeLabels[scope] ?? scope}</span>
        </label>)}
    </fieldset>
    <p className="break-words text-xs text-gray-400">Current grants · {current || 'none'}<br/>Replacement · {desired || 'none'}</p>
    {changedElsewhere && <p role="alert" className="text-amber-400">Permissions changed. Cancel and reopen to review them.</p>}
    {message && <p role="alert" className="text-amber-400">{message}</p>}
    <label className="flex items-center gap-2">
      <input type="checkbox" checked={confirmed} disabled={saving || changedElsewhere || initial === desired}
        onChange={e => setConfirmed(e.target.checked)} />
      Replace the full permission list for {peer.name}
    </label>
    <div className="flex gap-2">
      <button className={action} disabled={!confirmed || saving || changedElsewhere || initial === desired}
        onClick={() => save(draft)}>Save permissions</button>
      <button className={secondary} disabled={saving} onClick={() => { setDraft(null); setMessage('') }}>Cancel</button>
    </div>
  </div>
}

export function RunDecisions({ runId, finished }: { runId: string; finished: boolean }) {
  const [open, setOpen] = useState(false)
  const [rows, setRows] = useState<RunApproval[] | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!open) return
    let stopped = false
    let timer: ReturnType<typeof setTimeout> | undefined
    async function update() {
      try {
        const entries = await nodeApi.runApprovals(runId)
        if (!stopped) { setRows(entries.filter(item => item.run_id === runId)); setError('') }
      } catch (e) { if (!stopped) setError((e as Error).message) }
      if (!finished && !stopped) timer = setTimeout(update, 3000)
    }
    void update()
    return () => { stopped = true; clearTimeout(timer) }
  }, [runId, open, finished])
  return <details onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="cursor-pointer">Approval history for this run</summary>
    {error ? <p role="alert" className="text-amber-400">{error}</p>
      : rows === null ? <p>Loading decisions…</p>
      : !rows.length ? <p>No recorded approvals for this run.</p>
      : rows.map(item => <div key={item.approval_id} className="my-2 break-words text-xs">
        {new Date(item.asked_at * 1000).toLocaleString()} · {item.tool} · {item.risk} · {item.decision || 'awaiting decision'}
        <div className="text-gray-400">{item.task_id}</div>
      </div>)}
  </details>
}
