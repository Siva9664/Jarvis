// src/pages/Node.tsx — this device's own JARVIS node: model, peers, approvals, memory, learning, safety.
import React, { useCallback, useEffect, useState } from 'react'
import { Dictate, Speak, Unlock } from '../components/DesktopTools'
import { TaskHistory } from '../components/TaskHistory'
import ModelSetup from '../components/ModelSetup'
import { LocalProjects, PeerPermissions, RunDecisions } from '../components/NodeControls'
import { Approval, AssistantRun, AuditEntry, Candidate, Conflict, ControlEntry, Memory, MemoryConflict, NodeError, NodeStatus, Peer, QueuedTask, Resources, TrainingRun, nodeApi, nodeToken } from '../services/node'

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="card space-y-3">
      <h2 className="text-lg font-semibold">{title}</h2>
      {children}
    </section>
  )
}

const btn = 'px-3 py-1 rounded text-sm font-medium disabled:opacity-50'
const input = 'bg-gray-900 border border-gray-700 rounded px-2 py-1 text-sm w-full'

const panes = ['Assistant', 'Projects', 'Devices', 'Models', 'Memory', 'Safety'] as const

export default function Node() {
  const [token, setToken] = useState(nodeToken.get())
  if (!token) return <Unlock connected={setToken} />
  return <Workspace lock={() => { nodeToken.clear(); setToken('') }} />
}

function Workspace({ lock }: { lock: () => void }) {
  const [pane, setPane] = useState<typeof panes[number]>('Assistant')
  const [connection, setConnection] = useState('')
  const [status, setStatus] = useState<NodeStatus | null>(null)
  const [peers, setPeers] = useState<Peer[]>([])
  const [approvals, setApprovals] = useState<Approval[]>([])
  const [candidates, setCandidates] = useState<Candidate[]>([])
  const [activationPin, setActivationPin] = useState('')
  const [models, setModels] = useState<Awaited<ReturnType<typeof nodeApi.models>> | null>(null)
  const [inventory, setInventory] = useState<Awaited<ReturnType<typeof nodeApi.discover>> | null>(null)
  const [resources, setResources] = useState<Resources | null>(null)
  const [runs, setRuns] = useState<TrainingRun[]>([])
  const [conflicts, setConflicts] = useState<Conflict[]>([])
  const [memories, setMemories] = useState<Memory[]>([])
  const [memoryConflicts, setMemoryConflicts] = useState<MemoryConflict[]>([])
  const [pkgPath, setPkgPath] = useState('')
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [offer, setOffer] = useState<{ code: string; expires_at: number } | null>(null)
  const [join, setJoin] = useState({ address: '', code: '' })
  const [chat, setChat] = useState({ message: '', device: '', reply: '' })
  const [request, setRequest] = useState('')
  const [work, setWork] = useState<AssistantRun | null>(null)
  const [memory, setMemory] = useState({ fact: '', share: false, query: '', hits: [] as { id: string; content: string }[] })
  const [busy, setBusy] = useState(false)
  const [tasks, setTasks] = useState<QueuedTask[]>([])
  const [decisions, setDecisions] = useState<ControlEntry[]>([])
  const [pins, setPins] = useState<Record<string, string>>({})
  const [newPin, setNewPin] = useState({ current: '', pin: '' })
  const [pinSet, setPinSet] = useState(true)
  const [audit, setAudit] = useState<{ entries: AuditEntry[]; first_bad_entry: number | null } | null>(null)

  const refresh = useCallback(async () => {
    if (!nodeToken.get()) return
    try {
      const [s, p, a, l, t, d] = await Promise.all([nodeApi.status(), nodeApi.peers(), nodeApi.approvals(), nodeApi.learning(), nodeApi.tasks(), nodeApi.control()])
      setStatus(s); setPeers(p); setApprovals(a); setCandidates(l.pending); setTasks(t); setDecisions(d); setConnection('')
    } catch (e) {
      setConnection(e instanceof NodeError && e.status === 401 ? 'Wrong control token' : `Node unreachable: ${(e as Error).message}`)
    }
  }, [])

  const refreshSlow = useCallback(async () => {
    if (!nodeToken.get()) return
    const [m, inv, res, tr, cf, au, po, me, mc] = await Promise.allSettled([nodeApi.models(), nodeApi.discover(), nodeApi.resources(),
      nodeApi.training(), nodeApi.conflicts(), nodeApi.audit(), nodeApi.policy(),
      nodeApi.memories(), nodeApi.memoryConflicts()])
    if (m.status === 'fulfilled') setModels(m.value)
    if (inv.status === 'fulfilled') setInventory(inv.value)
    if (res.status === 'fulfilled') setResources(res.value)
    if (tr.status === 'fulfilled') setRuns(tr.value)
    if (cf.status === 'fulfilled') setConflicts(cf.value)
    if (au.status === 'fulfilled') setAudit(au.value)
    if (po.status === 'fulfilled') setPinSet(po.value.pin_set)
    if (me.status === 'fulfilled') setMemories(me.value)
    if (mc.status === 'fulfilled') setMemoryConflicts(mc.value)
  }, [])

  useEffect(() => {
    refresh()
    refreshSlow()
    const fast = setInterval(refresh, 2000)
    const slow = setInterval(refreshSlow, 10000)
    return () => { clearInterval(fast); clearInterval(slow) }
  }, [refresh, refreshSlow])

  // After this device restarted, show the plan that it is continuing.
  useEffect(() => {
    nodeApi.assistantRuns().then(all => setWork(w => w ?? all.find(r => !r.finished_at) ?? null)).catch(() => undefined)
  }, [])

  // Follow the assistant until it is finished; approvals appear in their own section meanwhile.
  useEffect(() => {
    if (!work || work.finished_at) return
    const timer = setTimeout(async () => {
      try { setWork(await nodeApi.assistantRun(work.id)) } catch (e) { setError((e as Error).message); setWork({ ...work }) }
    }, 1000)
    return () => clearTimeout(timer)
  }, [work])

  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    setError('')
    try { await fn(); await refresh() } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  const changeMemory = (fn: () => Promise<unknown>) => run(async () => { await fn(); await refreshSlow() })
  const deviceName = (id: string | null) => id === status?.device_id ? 'this device' : peers.find(p => p.device_id === id)?.name ?? id ?? 'another device'

  const estopActive = !!status?.estop?.active

  return (
    <div className="j-shell space-y-5">
      <header className="j-top">
        <div className="j-brand"><span>J</span> JARVIS</div>
        <div className="mr-auto text-sm">
          <b>{status?.name ?? 'This device'}</b>
          <p className={connection ? 'text-amber-300' : 'text-emerald-300'}>
            {connection ? 'Disconnected' : status ? 'Local node connected' : 'Connecting…'}
          </p>
        </div>
        <button className="btn-secondary" onClick={lock}>Lock</button>
        <button
          className={`${btn} ${estopActive ? 'bg-emerald-700' : 'bg-red-700'} text-white`}
          disabled={!status || !!connection}
          onClick={() => run(async () => {
            const { devices } = await nodeApi.estop(!estopActive)
            setNotice(Object.entries(devices).map(([id, st]) => `${peers.find(p => p.device_id === id)?.name ?? id}: ${st}`).join(' · '))
          })}
        >{estopActive ? 'Lift emergency stop' : 'EMERGENCY STOP (all devices)'}</button>
      </header>
      <nav aria-label="Workspace" className="j-tabs">
        {panes.map(p => <button key={p} aria-current={pane === p ? 'page' : undefined} onClick={() => setPane(p)}>{p}</button>)}
      </nav>
      {pane === 'Assistant' && <div className="j-hero">
        <div><p className="j-kicker">LOCAL ASSISTANT</p>
          <h1 className="text-2xl font-semibold">What can I help with?</h1></div>
        <div className={`j-reactor j-reactor-small ${busy ? "j-reactor-busy" : ""}`} aria-hidden="true"><i/><i/><i/><b>J</b></div>
        <div className="j-metrics">
          <span><strong>{status?.peers_connected.length ?? '–'}</strong>Peers online</span>
          <span><strong>{status?.running_tasks.length ?? '–'}</strong>Running</span>
          <span><strong>{approvals.length}</strong>To review</span>
        </div>
      </div>}
      {estopActive && <p role="alert" className="text-amber-300">Emergency stop is active. Check each device before resuming.</p>}
      {connection && <p role="alert" className="text-amber-300">{connection}. Retrying automatically. Lock to change the key.</p>}
      {error && <button role="alert" onClick={() => setError('')} className="text-amber-400 text-sm">{error} · Dismiss</button>}
      {notice && <div className="text-emerald-400 text-sm cursor-pointer" onClick={() => setNotice("")}>{notice}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {(pane === 'Safety' || approvals.length > 0) && <Section title={`Approvals (${approvals.length})`}>
          {approvals.length === 0 && <p className="text-sm text-gray-500">Nothing waiting.</p>}
          {approvals.map(a => (
            <div key={a.approval_id} className="border border-gray-700 rounded p-2 text-sm space-y-1">
              <div className="font-medium">{a.tool_name} on {peers.find(p => p.device_id === a.executor)?.name ?? a.executor}</div>
              <pre className="terminal-output">{JSON.stringify(a.payload, null, 2)}</pre>
              <div className="text-gray-400">{a.description}</div>
              {a.origin === 'untrusted' && <div className="text-amber-400">Requested after reading content you did not write.</div>}
              {a.error && <div className="text-red-400">{a.error}</div>}
              {a.risk_level === 'CONFIRM_PIN' && <input className={input} type="password" autoComplete="off" placeholder="Owner PIN" value={pins[a.approval_id] ?? ''}
                onChange={e => setPins({ ...pins, [a.approval_id]: e.target.value })} />}
              <div className="flex gap-2">
                <button className={`${btn} bg-emerald-700`} disabled={a.risk_level === 'CONFIRM_PIN' && !pins[a.approval_id]}
                  onClick={() => run(async () => { const pin = pins[a.approval_id]; setPins({}); await nodeApi.decide(a.approval_id, true, pin) })}>Approve</button>
                <button className={`${btn} bg-gray-700`} onClick={() => run(() => nodeApi.decide(a.approval_id, false))}>Decline</button>
              </div>
            </div>
          ))}
        </Section>}

        {(pane === 'Safety' || decisions.some(d => d.status === 'unconfirmed')) && <Section title="Decisions sent to other devices">
          {decisions.length === 0 && <p className="text-sm text-gray-500">None.</p>}
          {decisions.filter(d => pane === 'Safety' || d.status === 'unconfirmed').slice(0, 20).map(d => (
            <div key={d.id} className="text-sm">
              <b className={d.status === 'confirmed' ? 'text-emerald-400' : d.status === 'withdrawn' ? 'text-gray-400' : 'text-amber-400'}>{d.status}</b>
              {' '}{d.what} on {d.device_name} <span className="text-xs text-gray-500">{new Date(d.created_at * 1000).toLocaleString()}</span>
              {d.detail && <div className="text-xs text-gray-400">{d.detail}</div>}
            </div>
          ))}
        </Section>}

        {(pane === 'Projects') && <Section title="Tasks sent from this device">
          {tasks.length === 0 && <p className="text-sm text-gray-500">None.</p>}
          {tasks.map(t => (
            <div key={t.task_id} className="flex justify-between items-center text-sm">
              <div>
                {t.steps.map(s => String(s.arguments.command ?? s.tool)).join(' → ')}
                <span className="text-xs text-gray-500"> on {peers.find(p => p.device_id === t.device)?.name ?? t.device} · {
                  t.state === 'waiting' ? `device offline, waiting until ${new Date(t.expires_at * 1000).toLocaleString()}`
                    : t.state === 'sent' ? 'sent' : t.result?.success ? 'done' : t.result?.error || 'failed'}</span>
              </div>
              {t.state !== 'done' && <button className={`${btn} bg-gray-700`} onClick={() => run(() => nodeApi.cancelTask(t.task_id))}>Cancel</button>}
            </div>
          ))}
        </Section>}

        {(pane === 'Safety') && <Section title="Audit log">
          {audit?.first_bad_entry != null && <p className="text-sm text-red-400">Entry {audit.first_bad_entry} was altered or removed.</p>}
          {!pinSet && <p className="text-sm text-amber-400">No owner PIN is set on this device, so deleting files and security changes are refused.</p>}
          <div className="flex gap-2">
            {pinSet && <input className={input} type="password" placeholder="current PIN" value={newPin.current} onChange={e => setNewPin({ ...newPin, current: e.target.value })} />}
            <input className={input} type="password" placeholder="new PIN" value={newPin.pin} onChange={e => setNewPin({ ...newPin, pin: e.target.value })} />
            <button className={`${btn} bg-gray-700`} disabled={newPin.pin.length < 4} onClick={() => run(async () => {
              const p = newPin; setNewPin({ current: '', pin: '' }); await nodeApi.setPin(p.pin, p.current); setPinSet(true); setNotice('PIN saved')
            })}>Set PIN</button>
          </div>
          <div className="max-h-64 overflow-auto text-xs space-y-1">
            {audit?.entries.map(e => (
              <div key={e.seq}><span className="text-gray-500">{new Date(e.ts * 1000).toLocaleString()}</span> {e.event} {e.tool} {e.risk} — {e.outcome}{e.approver ? ` (${peers.find(p => p.device_id === e.approver)?.name ?? e.approver})` : ''}</div>
            ))}
          </div>
        </Section>}

        {pane === 'Projects' && <LocalProjects />}
        {pane === 'Projects' && status && <TaskHistory run={run} />}
        {pane === 'Devices' && status && <Section title="This device">
          <p>Peer port {status.mesh_port}</p>
          <p className="text-xs">Device ID <code>{status.device_id}</code></p>
          <p className="text-xs">Fingerprint <code>{status.fingerprint}</code></p>
        </Section>}

        {(pane === 'Assistant') && <Section title="Ask JARVIS">
          <p className="text-sm text-gray-400">Run an action here or on a paired device. Review any requested permissions before approving.</p>
          <Dictate onText={text => setRequest(r => [r, text].filter(Boolean).join(' '))} />
          <textarea aria-label="Assistant request" className={input} rows={3} value={request} onChange={e => setRequest(e.target.value)}
            placeholder="run the tests of app-a · fix shop · open firefox · which devices are online?" />
          <div className="flex gap-2">
            <button className={`${btn} bg-blue-600`} disabled={busy || !request.trim() || (!!work && !work.finished_at)}
              onClick={() => run(async () => { setWork(await nodeApi.assist(request)) })}>Run request</button>
            {work && !work.finished_at && <button className={`${btn} bg-gray-700`} onClick={() => run(() => nodeApi.cancelRun(work.id))}>Cancel</button>}
            {work?.app_task && <button className={`${btn} bg-gray-700`} onClick={() => run(async () => {
              await nodeApi.cancelTask(work.app_task!)
              setWork({ ...work, app_task: null })
            })}>Stop the app</button>}
          </div>
          {work && (
            <div className="text-sm space-y-2">
              <div className="text-xs text-gray-500">{work.state}{work.resumed > 0 ? ' · continued after a restart' : ''} · {work.plan.join(' → ')}</div>
              {work.waiting_for && <div className="text-amber-400">Waiting for {work.waiting_for} to come back.</div>}
              {work.steps.map((s, i) => (
                <details key={i} className="text-xs">
                  <summary>{s.status === 'done' ? '✓' : s.status === 'skipped' ? '–' : '✗'} {s.name}{s.attempt ? ` (attempt ${s.attempt})` : ''}</summary>
                  <pre className="whitespace-pre-wrap text-gray-400">{s.detail}</pre>
                </details>
              ))}
              <Speak text={work.reply || ''} />
              {work.reply && <pre className="terminal-output whitespace-pre-wrap">{work.reply}</pre>}
              {work.state === 'needs_input' && work.choices.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {work.choices.map(name => (
                    <button key={name} className={`${btn} bg-gray-700`} disabled={busy}
                      onClick={() => run(async () => {
                        if (work.asked_at) { await nodeApi.repeatStep(work.id, name === work.choices[0]); setWork(await nodeApi.assistantRun(work.id)) }
                        else setWork(await nodeApi.assist(name))
                      })}>{name}</button>
                  ))}
                </div>
              )}
              <RunDecisions key={work.id} runId={work.id} finished={!!work.finished_at} />
              {(work.schedule || work.models.length > 0) && (
                <details className="text-xs text-gray-400">
                  <summary>Why this device and model</summary>
                  {work.schedule && <div>{work.schedule.reason}</div>}
                  {Object.entries(work.schedule?.considered ?? {}).map(([name, why]) => <div key={name}>{name}: {why}</div>)}
                  {work.models.map((m, i) => <div key={i}>{m.step}: {m.reason}</div>)}
                </details>
              )}
            </div>
          )}
        </Section>}

        {(pane === 'Assistant') && <Section title="Chat with a model">
          <p className="text-sm text-gray-400">Ask a question without running tools. Choose where the model answers.</p>
          <Dictate onText={text => setChat(c => ({ ...c, message: [c.message, text].filter(Boolean).join(' ') }))} />
          <select aria-label="Answering device" className={input} value={chat.device} onChange={e => setChat({ ...chat, device: e.target.value })}>
            <option value="">This device's model</option>
            {peers.filter(p => p.connected).map(p => <option key={p.device_id} value={p.device_id}>{p.name}</option>)}
          </select>
          <textarea className={input} rows={2} aria-label="Chat message" value={chat.message} onChange={e => setChat({ ...chat, message: e.target.value })} />
          <button className={`${btn} bg-blue-600`} disabled={busy || !chat.message}
            onClick={() => run(async () => {
              const r = await nodeApi.chat(chat.message, chat.device || undefined)
              setChat(c => ({ ...c, reply: r.reply || r.error || '' }))
            })}>Send</button>
          <Speak text={chat.reply} />
          {chat.reply && <pre className="terminal-output whitespace-pre-wrap">{chat.reply}</pre>}
        </Section>}

        {(pane === 'Devices') && <Section title={`Devices (${peers.filter(p => !p.revoked).length} paired)`}>
          {peers.map(p => (
            <div key={p.device_id} className="space-y-2 border-b border-gray-700 pb-3 text-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className={p.connected ? 'text-emerald-400' : 'text-gray-500'}>●</span> {p.name}
                <span className="text-xs text-gray-500"> {p.revoked ? 'revoked' : p.scopes.join(', ')} · code {p.sas}</span>
              </div>
              {!p.revoked && (
                <div className="flex gap-2">
                  {p.connected && <button className={`${btn} bg-gray-700`} title="Two-way sync of facts you marked as shared"
                    onClick={() => run(async () => { const r = await nodeApi.memorySync(p.device_id); setNotice(`Memory sync with ${p.name}: pulled ${r.pulled}, pushed ${r.pushed}`) })}>Sync memory</button>}
                  <button className={`${btn} bg-gray-700`} onClick={() => {
                    if (window.confirm('Permanently revoke access for ' + p.name + '?')) void run(() => nodeApi.revoke(p.device_id))
                  }}>Revoke</button>
                </div>
              )}
              </div>
              <PeerPermissions peer={p} refresh={refresh} />
            </div>
          ))}
          <p className="text-xs text-gray-400">Pair only with a device you own. Verify the matching code on both devices.</p>
          <div className="flex gap-2">
            <button className={`${btn} bg-blue-600`} onClick={() => run(async () => setOffer(await nodeApi.offer(['status', 'chat', 'delegate'])))}>Show pairing code</button>
            {offer && <span className="font-mono text-lg tracking-widest">{offer.code}</span>}
          </div>
          <div className="flex gap-2">
            <input className={input} placeholder="address (host:port)" value={join.address} onChange={e => setJoin({ ...join, address: e.target.value })} />
            <input className={input} placeholder="code" value={join.code} onChange={e => setJoin({ ...join, code: e.target.value })} />
            <button className={`${btn} bg-blue-600`} onClick={() => run(() => nodeApi.join(join.address, join.code))}>Pair</button>
          </div>
          {status && status.discovered.length > 0 && (
            <p className="text-xs text-gray-500">On this network: {status.discovered.map(d => `${d.name} (${d.address})`).join(', ')}</p>
          )}
        </Section>}

        {(pane === 'Models') && <Section title="Models for this device"><ModelSetup /></Section>}

        {(pane === 'Models') && <Section title="Model">
          <p className="text-sm">Profile <b>{models?.profile}</b> · active <b>{models?.active_model?.name ?? (models?.routes.chat?.[0] || '—')}</b></p>
          <p className="text-xs text-gray-500">Fallbacks: {(models?.routes.chat || []).slice(1).join(', ') || 'none'} · tools route: {models?.routes.tools?.[0] || '—'}</p>
          {resources && (
            <p className="text-xs text-gray-400">
              RAM {Math.round(resources.ram_available_mb / 1024 * 10) / 10} / {Math.round(resources.ram_total_mb / 1024 * 10) / 10} GB free ·
              budget {Math.round(resources.memory_budget_mb / 1024 * 10) / 10} GB ·
              {resources.max_temp_c !== null ? ` ${Math.round(resources.max_temp_c)} °C ·` : ''}
              {resources.battery_percent !== null ? ` battery ${resources.battery_percent}%${resources.on_ac_power ? ' (charging)' : ''} ·` : ''}
              {resources.disk_free_gb !== null ? ` ${Math.round(resources.disk_free_gb)} GB disk free` : ''}
            </p>
          )}
          {inventory && <div className="space-y-2 text-sm">
            <p>Available in Ollama</p>
            {!inventory.ollama.length && <p className="text-gray-400">No models found. Start Ollama locally and install a model to use chat.</p>}
            <p className="text-xs text-gray-400">A model can be preferred here after it was checked on this device.</p>
            {inventory.ollama.map(name => <button key={name} className="btn-secondary mr-2" disabled={busy}
              onClick={() => run(async () => { await nodeApi.switchModel(name); await refreshSlow(); setNotice('Selected ' + name) })}>{name}</button>)}
          </div>}
          {(inventory?.registered || []).filter(m => m.status !== 'rejected').map(m => (
            <div key={m.name} className="flex justify-between items-center text-sm">
              <span>{m.name} <span className="text-xs text-gray-500">{m.backend} · {m.status}{typeof m.metrics.pass_rate === 'number' ? ` · pass ${m.metrics.pass_rate}` : ''}</span></span>
              {m.status === 'candidate' && (
                <button className={`${btn} bg-emerald-700`} title="Needs its checks and your PIN; undone if it does not answer"
                  onClick={() => run(async () => {
                    const r = await nodeApi.upgrade(m.name, activationPin)
                    setActivationPin('')
                    await refreshSlow()
                    setNotice(r.status === 'upgraded' ? `Now running ${r.active}` : `Upgrade failed health check (${r.health.error}); still running ${r.active ?? 'the previous model'}`)
                  })}>Activate</button>
              )}
            </div>
          ))}
          {(inventory?.registered || []).some(m => m.status === 'candidate') && (
            <input className={input} type="password" autoComplete="off" aria-label="PIN to activate a model" placeholder="Your PIN, to activate a model of your own"
              value={activationPin} onChange={e => setActivationPin(e.target.value)} />
          )}
          <div className="flex gap-2">
            <input className={input} placeholder="Model package folder (with manifest.json)" value={pkgPath} onChange={e => setPkgPath(e.target.value)} />
            <button className={`${btn} bg-blue-600`} onClick={() => run(async () => { const e = await nodeApi.install(pkgPath); setNotice(`Installed ${e.name} (checksum verified) as a candidate`); setPkgPath('') })}>Install</button>
          </div>
          <button className={`${btn} bg-gray-700`} onClick={() => run(async () => { await nodeApi.rollback(); await refreshSlow() })}>Roll back to previous model</button>
        </Section>}

        {(pane === 'Models') && <Section title="Training">
          {runs.length === 0 && <p className="text-sm text-gray-500">No training runs on this device. Training runs where the model lab is installed; finished models arrive here as packages.</p>}
          {runs.map(r => (
            <div key={r.run} className="text-sm space-y-1">
              <div className="flex justify-between"><span><b>{r.run}</b> <span className="text-xs text-gray-500">{r.base_model} · {r.state}</span></span>
                <span className="text-xs">step {r.step}/{r.max_steps}{r.loss !== null ? ` · loss ${r.loss}` : ''}{r.val_loss !== null ? ` · val ${r.val_loss}` : ''}</span></div>
              <div className="h-1.5 bg-gray-800 rounded"><div className="h-1.5 bg-blue-500 rounded" style={{ width: `${Math.round((r.progress || 0) * 100)}%` }} /></div>
              {r.result && <p className="text-xs text-gray-500">validation loss {r.result.val_loss_before} → {r.result.val_loss_after}</p>}
            </div>
          ))}
        </Section>}

        {(pane === 'Memory') && <Section title="Memory">
          <div className="flex gap-2">
            <input className={input} placeholder="Teach JARVIS something" value={memory.fact} onChange={e => setMemory({ ...memory, fact: e.target.value })} />
            <label className="text-xs text-gray-400 flex items-center gap-1"><input type="checkbox" checked={memory.share} onChange={e => setMemory({ ...memory, share: e.target.checked })} /> share with my devices</label>
            <button className={`${btn} bg-blue-600`} onClick={() => changeMemory(async () => { await nodeApi.learn(memory.fact, memory.share); setMemory(m => ({ ...m, fact: '' })) })}>Remember</button>
          </div>
          <div className="flex gap-2">
            <input className={input} placeholder="Search memory" value={memory.query} onChange={e => setMemory({ ...memory, query: e.target.value })} />
            <button className={`${btn} bg-gray-700`} onClick={() => run(async () => { const hits = await nodeApi.search(memory.query); setMemory(m => ({ ...m, hits })) })}>Search</button>
          </div>
          {memory.hits.map(h => <p key={h.id} className="text-sm text-gray-300">• {h.content}</p>)}
          {memoryConflicts.map(c => (
            <div key={c.memory_id} className="text-sm border border-amber-700 rounded p-2 space-y-1">
              <p className="text-amber-400 text-xs">Changed on two devices at once. Which one is right?</p>
              {c.versions.map(v => (
                <div key={v.content} className="flex items-center gap-2">
                  <button className={`${btn} bg-emerald-700`} disabled={busy} onClick={() => changeMemory(() => nodeApi.resolveMemory(c.memory_id, v.content))}>Keep this</button>
                  <span>{v.content} <span className="text-xs text-gray-500">({deviceName(v.device)}, {new Date(v.changed_at * 1000).toLocaleString()}{v.shown ? ', used until you decide' : ''})</span></span>
                </div>
              ))}
            </div>
          ))}
          <details>
            <summary className="text-sm text-gray-400 cursor-pointer">Everything remembered ({memories.length})</summary>
            {memories.map(m => (
              <div key={m.id} className="flex items-center gap-2 text-sm py-1">
                <span className="mr-auto">{m.content} <span className="text-xs text-gray-500">{m.share_scope === 'trusted_devices' ? 'shared with my devices' : 'only on this device'}</span></span>
                <button className={`${btn} bg-gray-700`} disabled={busy} onClick={() => changeMemory(() => nodeApi.shareMemory(m.id, m.share_scope === 'local_only'))}>{m.share_scope === 'local_only' ? 'Share' : 'Stop sharing'}</button>
                <button className={`${btn} bg-red-700`} disabled={busy} onClick={() => confirm(`Forget "${m.content}"${m.share_scope === 'trusted_devices' ? ' on all your devices' : ''}?`) && changeMemory(() => nodeApi.forgetMemory(m.id))}>Forget</button>
              </div>
            ))}
          </details>
        </Section>}

        {(pane === 'Memory') && <Section title={`Learning — ${candidates.length} examples awaiting your approval`}>
          <p className="text-xs text-gray-500">Nothing is used for training unless you approve it. Sensitive data is never proposed.</p>
          {conflicts.map(c => (
            <div key={c.record_id} className="text-sm border border-amber-700 rounded p-2">
              <p className="text-amber-400 text-xs">These disagree — tell me which is right (search and correct it in Memory):</p>
              <p>• {c.content}</p>
              {c.conflicts_with.map(o => <p key={o.memory_id}>• {o.content}</p>)}
            </div>
          ))}
          {candidates.slice(0, 5).map(c => (
            <div key={c.id} className="text-sm border border-gray-700 rounded p-2">
              {c.messages.filter(m => m.role !== 'tool' && m.content).map((m, i) => <p key={i}><b>{m.role}:</b> {m.content}</p>)}
              <div className="flex gap-2 mt-1">
                <button className={`${btn} bg-emerald-700`} onClick={() => run(() => nodeApi.decideCandidate(c.id, true))}>Use for training</button>
                <button className={`${btn} bg-gray-700`} onClick={() => run(() => nodeApi.decideCandidate(c.id, false))}>Reject</button>
              </div>
            </div>
          ))}
        </Section>}
      </div>
    </div>
  )
}
