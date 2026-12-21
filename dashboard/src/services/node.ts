// Client for this device's own JARVIS node (agent/jarvis_agent/node.py control API).
// The node listens on 127.0.0.1 only; the desktop app (Tauri) reads the token from
// <node data dir>/control.token, a browser session asks the owner to paste it once.

export const desktop = !!document.querySelector('meta[name="jarvis-desktop"]')
const NODE_BASE = desktop ? window.location.origin : (import.meta.env.VITE_NODE_BASE || 'http://127.0.0.1:47471')
const TOKEN_KEY = 'jarvis.node.token'

// Discard the old persistent credential. Desktop and development keep it in this tab only.
localStorage.removeItem(TOKEN_KEY)
export const nodeToken = {
  get: () => sessionStorage.getItem(TOKEN_KEY) || '',
  set: (t: string) => sessionStorage.setItem(TOKEN_KEY, t.trim()),
  clear: () => sessionStorage.removeItem(TOKEN_KEY),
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
  origin?: string
  expires_at?: number
  error?: string | null
}

export interface AuditEntry { seq: number; ts: number; event: string; tool: string | null; risk: string | null; origin: string | null; requester: string | null; approver: string | null; outcome: string | null; detail: string | null }

export interface QueuedTask {
  task_id: string; device: string; state: 'waiting' | 'sent' | 'done'; project: string | null
  steps: { tool: string; arguments: Record<string, unknown> }[]; expires_at: number
  result: { success: boolean; error?: string | null } | null
}

export interface RunApproval {
  approval_id: string
  run_id: string
  task_id: string
  tool: string | null
  risk: string | null
  asked_at: number
  decision: string | null
  decided_at: number | null
}

export interface AssistantRun {
  waiting_for: string | null; asked_at: number | null; resumed: number
  id: string; choices: string[]; state: 'planning' | 'running' | 'done' | 'partial' | 'failed' | 'queued' | 'needs_input' | 'cancelled'
  reply: string; plan: string[]; finished_at: number | null; app_task: string | null
  schedule: { reason: string; considered: Record<string, string> } | null
  models: { step: string; model: string | null; reason: string }[]
  steps: { name: string; status: string; detail: string; attempt?: number }[]
}

export interface Candidate {
  id: string
  category: string
  status: string
  messages: { role: string; content: string }[]
}

export interface InstalledPackage { name: string; path: string; quant: string; bytes: number }
export interface RegisteredModel { name: string; backend: string; ref: string; status: string; metrics: Record<string, unknown> }
export interface Resources {
  ram_available_mb: number; ram_total_mb: number; max_temp_c: number | null
  battery_percent: number | null; on_ac_power: boolean; disk_free_gb: number | null; memory_budget_mb: number
}
export interface ModelJob {
  model: string; state: 'downloading' | 'checking' | 'done' | 'failed' | 'cancelled'
  done: number; total: number; error: string | null; passed: string[] | null
}
export interface ModelSetup {
  runtime: { kind: string | null; name: string | null; help?: string }
  profile: string; about: string; shortfall: string | null; ready: boolean; disk_free_gb: number
  offers: { model: string; about: string; size_bytes: number; installed: string | null; checked: boolean; passed: string[] }[]
  try_smaller: { model: string; size_bytes: number }[]
  others_checked: Record<string, string[]>
  job: ModelJob | null
}
export interface TrainingRun {
  run: string; base_model: string; dataset: string; state: string; step: number; max_steps: number
  progress: number | null; loss: number | null; val_loss: number | null
  curve: { step: number; loss: number }[]; checkpoints: string[]
  result: { status: string; steps: number; val_loss_before: number; val_loss_after: number } | null
}
export interface FinishedTask { id: string; run_id: string; project: string; device: string; task_type: string; state: 'done' | 'failed'; result: string; finished_at: number; feedback: { good: boolean; note: string } | null }
export interface NodeSettings { task_history: boolean; timezone: string | null }
export interface Memory { id: string; kind: string; key: string | null; content: string; source: string; share_scope: 'local_only' | 'trusted_devices'; device: string | null; updated_at: number }
export interface MemoryConflict { memory_id: string; versions: { content: string; device: string | null; shown: boolean; changed_at: number }[] }
export interface Conflict { record_id: string; memory_id: string; content: string; conflicts_with: { memory_id: string; content: string }[] }
export interface UpgradeResult { status: 'upgraded' | 'rolled_back'; active: string | null; health: { ok: boolean; error?: string } }

export interface ControlEntry {
  id: string; device: string; device_name: string; about: string; detail: string; created_at: number; expires_at: number
  what: 'approve' | 'refuse' | 'cancel' | 'emergency stop' | 'lift emergency stop'
  status: 'unconfirmed' | 'confirmed' | 'refused' | 'withdrawn'
}
export interface ProjectRules { network_in_tests: boolean; memory_mb: number | null }

export const nodeApi = {
  control: () => call<ControlEntry[]>('/control'),
  transcribe: (audio: ArrayBuffer) => call<{ text: string }>('/voice/transcribe', {
    method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: audio,
  }),
  status: () => call<NodeStatus>('/status'),
  peers: () => call<Peer[]>('/peers'),
  setScopes: (id: string, scopes: string[]) =>
    post<{ updated: boolean }>(`/peers/${encodeURIComponent(id)}/scopes`, { scopes }),
  projects: () => call<Record<string, string>>('/projects'),
  projectRules: () => call<{ isolated: boolean; why_not: string | null; projects: Record<string, ProjectRules> }>('/projects/rules'),
  setProjectRules: (name: string, rules: ProjectRules, pin: string) =>
    call<{ ok: boolean }>(`/projects/${encodeURIComponent(name)}/rules`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...rules, pin }),
    }),
  addProject: (path: string) => post<{ name: string }>('/projects', { path }),
  allowProject: (path: string, pin: string) => post<{ projects: string[] }>('/policy/projects', { path, pin }),
  offer: (scopes: string[]) => post<{ code: string; expires_at: number; scopes: string[] }>('/pair/offer', { scopes }),
  join: (address: string, code: string) => post<{ device_id: string; name: string; sas: string }>('/pair/join', { address, code }),
  revoke: (id: string) => post<{ revoked: boolean }>(`/peers/${id}/revoke`),
  approvals: () => call<Approval[]>('/approvals'),
  decide: (id: string, approved: boolean, pin?: string) => post(`/approvals/${id}`, { approved, pin }),
  estop: (active: boolean) => post<{ devices: Record<string, string> }>('/estop', { active }),
  setPin: (pin: string, current: string) => post('/pin', { pin, current }),
  policy: () => call<{ version: string; pin_set: boolean; projects: string[] }>('/policy'),
  audit: (limit = 30) => call<{ entries: AuditEntry[]; first_bad_entry: number | null }>(`/audit?limit=${limit}`),
  runApprovals: (id: string) => call<RunApproval[]>(`/runs/${encodeURIComponent(id)}/approvals`),
  assistantRuns: () => call<AssistantRun[]>('/runs'),
  repeatStep: (id: string, again: boolean) => post<{ ok: boolean }>(`/runs/${id}/repeat`, { again }),
  assist: (text: string) => post<AssistantRun>('/assist', { text, wait_seconds: 1 }),
  assistantRun: (id: string) => call<AssistantRun>(`/runs/${id}`),
  cancelRun: (id: string) => post<{ cancelled: boolean }>(`/runs/${id}/cancel`),
  chat: (message: string, device?: string) => post<{ reply: string; ok?: boolean; error?: string; model?: string }>('/chat', { message, device }),
  delegate: (device: string, tool: string, args: Record<string, unknown>) => post('/delegate', { device, tool, arguments: args }),
  tasks: () => call<QueuedTask[]>('/tasks?limit=20'),
  cancelTask: (id: string) => post<{ cancelled: boolean }>(`/tasks/${id}/cancel`),
  models: () => call<{ profile: string; active_model: { name: string } | null; routes: Record<string, string[]>; backends: Record<string, boolean> }>('/models'),
  switchModel: (model: string) => post('/models/switch', { model }),
  rollback: () => post<{ name: string }>('/models/rollback'),
  learn: (content: string, share = false) => post('/memory', { content, share }),
  memorySync: (id: string) => post<{ pulled: number; pushed: number; refused: number; error: string | null }>(`/peers/${id}/memory/sync`),
  settings: () => call<NodeSettings>('/settings'),
  changeSettings: (changes: Partial<NodeSettings>) => call<NodeSettings>('/settings', { method: 'PUT', body: JSON.stringify(changes) }),
  history: () => call<FinishedTask[]>('/history'),
  rateRun: (id: string, good: boolean) => post(`/runs/${id}/feedback`, { good }),
  memories: () => call<Memory[]>('/memory'),
  memoryConflicts: () => call<MemoryConflict[]>('/memory/conflicts'),
  resolveMemory: (id: string, content: string) => post(`/memory/${id}/resolve`, { content }),
  shareMemory: (id: string, share: boolean) => post<{ id: string }>(`/memory/${id}/share`, { share }),
  forgetMemory: (id: string) => call(`/memory/${id}`, { method: 'DELETE' }),
  discover: () => call<{ packages: InstalledPackage[]; ollama: string[]; registered: RegisteredModel[] }>('/models/discover'),
  resources: () => call<Resources>('/models/resources'),
  install: (package_dir: string, quant?: string) => post<RegisteredModel>('/models/install', { package_dir, quant }),
  upgrade: (model: string, pin: string) => post<UpgradeResult>('/models/upgrade', { model, pin }),
  modelSetup: () => call<ModelSetup>('/models/setup'),
  setUpModel: (model: string, download = true) => post<ModelJob>('/models/setup', { model, download }),
  cancelModelSetup: () => post<{ cancelled: boolean }>('/models/setup/cancel'),
  training: () => call<TrainingRun[]>('/training'),
  conflicts: () => call<Conflict[]>('/learning/conflicts'),
  search: (q: string) => call<{ id: string; content: string; score: number }[]>(`/memory/search?q=${encodeURIComponent(q)}`),
  learning: () => call<{ stats: Record<string, unknown>; pending: Candidate[] }>('/learning'),
  decideCandidate: (id: string, approved: boolean) => post(`/learning/${id}`, { approved }),
}
