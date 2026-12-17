// src/pages/Node.tsx — this device's own JARVIS node: model, peers, approvals, memory, learning, safety.
import React, { useCallback, useEffect, useState } from 'react'
import { Approval, Candidate, NodeError, NodeStatus, Peer, nodeApi, nodeToken } from '../services/node'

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

export default function Node() {
  const [token, setToken] = useState(nodeToken.get())
  const [status, setStatus] = useState<NodeStatus | null>(null)
  const [peers, setPeers] = useState<Peer[]>([])
  const [approvals, setApprovals] = useState<Approval[]>([])
  const [candidates, setCandidates] = useState<Candidate[]>([])
  const [models, setModels] = useState<Awaited<ReturnType<typeof nodeApi.models>> | null>(null)
  const [error, setError] = useState('')
  const [offer, setOffer] = useState<{ code: string; expires_at: number } | null>(null)
  const [join, setJoin] = useState({ address: '', code: '' })
  const [chat, setChat] = useState({ message: '', device: '', reply: '' })
  const [memory, setMemory] = useState({ fact: '', query: '', hits: [] as { id: string; content: string }[] })
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    if (!nodeToken.get()) return
    try {
      const [s, p, a, l] = await Promise.all([nodeApi.status(), nodeApi.peers(), nodeApi.approvals(), nodeApi.learning()])
      setStatus(s); setPeers(p); setApprovals(a); setCandidates(l.pending); setError('')
    } catch (e) {
      setError(e instanceof NodeError && e.status === 401 ? 'Wrong control token' : `Node unreachable: ${(e as Error).message}`)
    }
  }, [])

  useEffect(() => {
    refresh()
    nodeApi.models().then(setModels).catch(() => undefined)
    const t = setInterval(refresh, 2000)
    return () => clearInterval(t)
  }, [refresh, token])

  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    try { await fn(); await refresh() } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  if (!token) {
    return (
      <div className="p-6 max-w-lg space-y-3">
        <h1 className="text-2xl font-bold">Connect to this device</h1>
        <p className="text-sm text-gray-400">Paste the control token from <code>~/.jarvis/node/control.token</code>. It never leaves this device.</p>
        <input className={input} type="password" onChange={e => nodeToken.set(e.target.value)} />
        <button className={`${btn} bg-blue-600`} onClick={() => setToken(nodeToken.get())}>Connect</button>
      </div>
    )
  }

  const estopActive = !!status?.estop?.active

  return (
    <div className="p-6 space-y-4">
      <header className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">{status?.name ?? 'This device'}</h1>
          <p className="text-xs text-gray-500">{status?.device_id} · fingerprint {status?.fingerprint}</p>
        </div>
        <button
          className={`${btn} ${estopActive ? 'bg-emerald-700' : 'bg-red-700'} text-white`}
          disabled={busy}
          onClick={() => run(() => nodeApi.estop(!estopActive))}
        >{estopActive ? 'Lift emergency stop' : 'EMERGENCY STOP (all devices)'}</button>
      </header>
      {error && <div className="text-amber-400 text-sm">{error}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Section title={`Approvals (${approvals.length})`}>
          {approvals.length === 0 && <p className="text-sm text-gray-500">Nothing waiting.</p>}
          {approvals.map(a => (
            <div key={a.approval_id} className="border border-gray-700 rounded p-2 text-sm space-y-1">
              <div className="font-medium">{a.tool_name} on {peers.find(p => p.device_id === a.executor)?.name ?? a.executor}</div>
              <pre className="terminal-output">{JSON.stringify(a.payload, null, 2)}</pre>
              <div className="flex gap-2">
                <button className={`${btn} bg-emerald-700`} onClick={() => run(() => nodeApi.decide(a.approval_id, true))}>Approve</button>
                <button className={`${btn} bg-gray-700`} onClick={() => run(() => nodeApi.decide(a.approval_id, false))}>Decline</button>
              </div>
            </div>
          ))}
        </Section>

        <Section title="Chat">
          <select className={input} value={chat.device} onChange={e => setChat({ ...chat, device: e.target.value })}>
            <option value="">This device's model</option>
            {peers.filter(p => p.connected).map(p => <option key={p.device_id} value={p.device_id}>{p.name}</option>)}
          </select>
          <textarea className={input} rows={2} value={chat.message} onChange={e => setChat({ ...chat, message: e.target.value })} />
          <button className={`${btn} bg-blue-600`} disabled={busy || !chat.message}
            onClick={() => run(async () => {
              const r = await nodeApi.chat(chat.message, chat.device || undefined)
              setChat(c => ({ ...c, reply: r.reply || r.error || '' }))
            })}>Send</button>
          {chat.reply && <pre className="terminal-output whitespace-pre-wrap">{chat.reply}</pre>}
        </Section>

        <Section title={`Devices (${peers.filter(p => !p.revoked).length} paired)`}>
          {peers.map(p => (
            <div key={p.device_id} className="flex justify-between items-center text-sm">
              <div>
                <span className={p.connected ? 'text-emerald-400' : 'text-gray-500'}>●</span> {p.name}
                <span className="text-xs text-gray-500"> {p.revoked ? 'revoked' : p.scopes.join(', ')} · code {p.sas}</span>
              </div>
              {!p.revoked && <button className={`${btn} bg-gray-700`} onClick={() => run(() => nodeApi.revoke(p.device_id))}>Revoke</button>}
            </div>
          ))}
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
        </Section>

        <Section title="Model">
          <p className="text-sm">Profile <b>{models?.profile}</b> · active <b>{models?.active_model?.name ?? (models?.routes.chat?.[0] || '—')}</b></p>
          <p className="text-xs text-gray-500">Fallbacks: {(models?.routes.chat || []).slice(1).join(', ') || 'none'}</p>
          <button className={`${btn} bg-gray-700`} onClick={() => run(async () => { await nodeApi.rollback(); setModels(await nodeApi.models()) })}>Roll back to previous model</button>
        </Section>

        <Section title="Memory">
          <div className="flex gap-2">
            <input className={input} placeholder="Teach JARVIS something" value={memory.fact} onChange={e => setMemory({ ...memory, fact: e.target.value })} />
            <button className={`${btn} bg-blue-600`} onClick={() => run(async () => { await nodeApi.learn(memory.fact); setMemory(m => ({ ...m, fact: '' })) })}>Remember</button>
          </div>
          <div className="flex gap-2">
            <input className={input} placeholder="Search memory" value={memory.query} onChange={e => setMemory({ ...memory, query: e.target.value })} />
            <button className={`${btn} bg-gray-700`} onClick={() => run(async () => { const hits = await nodeApi.search(memory.query); setMemory(m => ({ ...m, hits })) })}>Search</button>
          </div>
          {memory.hits.map(h => <p key={h.id} className="text-sm text-gray-300">• {h.content}</p>)}
        </Section>

        <Section title={`Learning — ${candidates.length} examples awaiting your approval`}>
          <p className="text-xs text-gray-500">Nothing is used for training unless you approve it. Sensitive data is never proposed.</p>
          {candidates.slice(0, 5).map(c => (
            <div key={c.id} className="text-sm border border-gray-700 rounded p-2">
              {c.messages.filter(m => m.role !== 'tool' && m.content).map((m, i) => <p key={i}><b>{m.role}:</b> {m.content}</p>)}
              <div className="flex gap-2 mt-1">
                <button className={`${btn} bg-emerald-700`} onClick={() => run(() => nodeApi.decideCandidate(c.id, true))}>Use for training</button>
                <button className={`${btn} bg-gray-700`} onClick={() => run(() => nodeApi.decideCandidate(c.id, false))}>Reject</button>
              </div>
            </div>
          ))}
        </Section>
      </div>
    </div>
  )
}
