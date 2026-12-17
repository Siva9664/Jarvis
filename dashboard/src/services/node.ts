// Client for this device's own JARVIS node (agent/jarvis_agent/node.py control API).
// The node listens on 127.0.0.1 only; the desktop app (Tauri) reads the token from
// <node data dir>/control.token, a browser session asks the owner to paste it once.

const NODE_BASE = import.meta.env.VITE_NODE_BASE || 'http://127.0.0.1:47471'
const TOKEN_KEY = 'jarvis.node.token'

export const nodeToken = {
  get: () => localStorage.getItem(TOKEN_KEY) || '',
  set: (t: string) => localStorage.setItem(TOKEN_KEY, t.trim()),
  clear: () => localStorage.removeItem(TOKEN_KEY),
}

export class NodeError extends Error {
  constructor(public status: number, message: string) {
    super(message)
  }
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`${NODE_BASE}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${nodeToken.get()}`, ...(init.headers || {}) },
  })
  if (!res.ok) {
    let detail = res.statusText
    try { detail = (await res.json()).detail || detail } catch { /* not JSON */ }
    throw new NodeError(res.status, typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return res.json() as Promise<T>
}

const post = <T>(path: string, body: unknown = {}) => call<T>(path, { method: 'POST', body: JSON.stringify(body) })

export interface NodeStatus {
  device_id: string
  name: string
  fingerprint: string
  mesh_port: number
  estop: { active: boolean; by?: string; ts: number }
  running_tasks: string[]
  pending_approvals: number
  peers_connected: string[]
  discovered: { device_id: string; name: string; address: string }[]
}

export interface Peer {
  device_id: string
  name: string
  scopes: string[]
  revoked: boolean
  address?: string
  last_seen?: number
  connected: boolean
  capabilities: Record<string, unknown>
  sas: string
}

export interface Approval {
  approval_id: string
  executor: string
  task_id: string
  tool_name: string
  description: string
  payload: Record<string, unknown>
  risk_level?: string
}

export interface Candidate {
  id: string
  category: string
  status: string
  messages: { role: string; content: string }[]
}

export const nodeApi = {
  status: () => call<NodeStatus>('/status'),
  peers: () => call<Peer[]>('/peers'),
  offer: (scopes: string[]) => post<{ code: string; expires_at: number; scopes: string[] }>('/pair/offer', { scopes }),
  join: (address: string, code: string) => post<{ device_id: string; name: string; sas: string }>('/pair/join', { address, code }),
  revoke: (id: string) => post<{ revoked: boolean }>(`/peers/${id}/revoke`),
  approvals: () => call<Approval[]>('/approvals'),
  decide: (id: string, approved: boolean) => post(`/approvals/${id}`, { approved }),
  estop: (active: boolean) => post('/estop', { active }),
  chat: (message: string, device?: string) => post<{ reply: string; ok?: boolean; error?: string; model?: string }>('/chat', { message, device }),
  delegate: (device: string, tool: string, args: Record<string, unknown>) => post('/delegate', { device, tool, arguments: args }),
  models: () => call<{ profile: string; active_model: { name: string } | null; routes: Record<string, string[]>; backends: Record<string, boolean> }>('/models'),
  switchModel: (model: string) => post('/models/switch', { model }),
  rollback: () => post<{ name: string }>('/models/rollback'),
  learn: (content: string) => post('/memory', { content }),
  search: (q: string) => call<{ id: string; content: string; score: number }[]>(`/memory/search?q=${encodeURIComponent(q)}`),
  learning: () => call<{ stats: Record<string, unknown>; pending: Candidate[] }>('/learning'),
  decideCandidate: (id: string, approved: boolean) => post(`/learning/${id}`, { approved }),
}
