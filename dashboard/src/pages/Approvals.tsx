// src/pages/Approvals.tsx — what waits for the owner's yes or no on the hub's devices.
import React, { useEffect, useMemo, useState } from 'react'
import { useJarvisStore } from '../hooks/useJarvisStore'
import { Approval } from '../services/api'

const btn = 'px-3 py-1 rounded text-sm disabled:opacity-40'

function diffSummary(diff: string) {
  const lines = diff.split('\n')
  const files = lines.filter(l => l.startsWith('+++ ')).map(l => l.slice(4).trim())
  const changed = (sign: string) => lines.filter(l => l.startsWith(sign) && !l.startsWith(sign.repeat(3) + ' ')).length
  return { files: files.join(', ') || 'file', added: changed('+'), removed: changed('-') }
}

function Diff({ text }: { text: string }) {
  const { files, added, removed } = diffSummary(text)
  return (
    <details open={added + removed <= 40}>
      <summary className="cursor-pointer text-sm">
        {files}: <span className="text-emerald-400">+{added}</span> <span className="text-red-400">−{removed}</span> lines
      </summary>
      <pre className="terminal-output mt-1">
        {text.split('\n').map((line, i) => (
          <div key={i} className={line.startsWith('+') ? 'text-emerald-400' : line.startsWith('-') ? 'text-red-400' : 'text-gray-400'}>{line || ' '}</div>
        ))}
      </pre>
    </details>
  )
}

function ApprovalCard({ approval, device, online, onAnswer }: {
  approval: Approval
  device: string
  online: boolean
  onAnswer: (approved: boolean, pin?: string) => Promise<void>
}) {
  const deadline = useMemo(() => Date.now() + approval.expires_in_seconds * 1000, [approval.approval_id])
  const [left, setLeft] = useState(approval.expires_in_seconds)
  const [pin, setPin] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const timer = setInterval(() => setLeft(Math.max(0, Math.ceil((deadline - Date.now()) / 1000))), 500)
    return () => clearInterval(timer)
  }, [deadline])

  const needsPin = approval.risk_level === 'CONFIRM_PIN'
  const expired = left <= 0
  // The diff is shown on its own, and the new file content is the same change again.
  const details = Object.entries(approval.payload).filter(([key]) => !(approval.diff && (key === 'diff' || key === 'content')))

  const answer = async (approved: boolean) => {
    setBusy(true)
    setError('')
    try {
      await onAnswer(approved, approved && needsPin ? pin : undefined)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setPin('')
      setBusy(false)
    }
  }

  return (
    <div className="card space-y-2" data-approval={approval.approval_id}>
      <div className="flex justify-between items-start gap-4">
        <div>
          <h2 className="font-medium text-gray-200">{(approval.tool_name || approval.action_type).replace(/_/g, ' ')}</h2>
          <p className="text-sm text-gray-400">on <b>{device}</b>{!online && <span className="text-amber-400"> (offline)</span>}</p>
        </div>
        <span className={`text-sm ${left < 30 ? 'text-amber-400' : 'text-gray-400'}`}>
          {expired ? 'expired' : `expires in ${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`}
        </span>
      </div>
      <dl className="text-sm space-y-1">
        {details.map(([key, value]) => (
          <div key={key}>
            <dt className="text-gray-500">{key.replace(/_/g, ' ')}</dt>
            <dd><pre className="whitespace-pre-wrap break-all">{typeof value === 'string' ? value : JSON.stringify(value, null, 2)}</pre></dd>
          </div>
        ))}
      </dl>
      {approval.diff && <Diff text={approval.diff} />}
      <p className="text-sm text-gray-400">{approval.description}</p>
      {error && <p className="text-sm text-red-400" role="alert">{error}</p>}
      <form className="flex flex-wrap items-center gap-2" onSubmit={e => { e.preventDefault(); answer(true) }}>
        {needsPin && (
          <input type="password" inputMode="numeric" autoComplete="off" placeholder="Owner PIN" aria-label="Owner PIN" value={pin}
            onChange={e => setPin(e.target.value)} className="bg-gray-900 border border-gray-700 rounded px-2 py-1 text-sm" />
        )}
        <button type="submit" className={`${btn} bg-emerald-700`} disabled={busy || expired || (needsPin && !pin)}>Approve</button>
        <button type="button" className={`${btn} bg-gray-700`} disabled={busy || expired} onClick={() => answer(false)}>Reject</button>
      </form>
    </div>
  )
}

export default function Approvals() {
  const { pendingApprovals, devices, refreshApprovals, resolveApproval, wsConnected } = useJarvisStore()

  useEffect(() => { // expired requests leave the list, and nothing is missed while the live link is down
    const timer = setInterval(refreshApprovals, 5000)
    return () => clearInterval(timer)
  }, [refreshApprovals])

  return (
    <div className="p-6 space-y-4 max-w-3xl">
      <header className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Waiting for your approval ({pendingApprovals.length})</h1>
        <span className={`text-sm ${wsConnected ? 'text-emerald-400' : 'text-gray-500'}`}>{wsConnected ? 'Live' : 'Not connected'}</span>
      </header>
      {pendingApprovals.length === 0 && <p className="text-sm text-gray-500">Nothing is waiting.</p>}
      {pendingApprovals.map(a => {
        const device = devices.find(d => d.device_id === a.device_id)
        return (
          <ApprovalCard key={a.approval_id} approval={a} device={device?.name ?? a.device_id} online={!!device?.ws_connected}
            onAnswer={(approved, pin) => resolveApproval(a.approval_id, approved, pin)} />
        )
      })}
    </div>
  )
}
