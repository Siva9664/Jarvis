// JARVIS Dashboard — API Service & WebSocket Client
// Communicates with the Central Brain FastAPI backend.

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'
const WS_BASE = import.meta.env.VITE_WS_BASE || 'ws://localhost:8000'

// The hub answers only the owner's clients: the cluster secret is exchanged once for a token that expires.
// The token is kept for this browser tab only, the secret is never stored.
const TOKEN_KEY = 'jarvis.hub.token'
const LOGIN_EVENT = 'jarvis-hub-login'

export const hubToken = {
  get: () => sessionStorage.getItem(TOKEN_KEY) || '',
  set: (t: string) => { sessionStorage.setItem(TOKEN_KEY, t); window.dispatchEvent(new Event(LOGIN_EVENT)) },
  clear: () => { sessionStorage.removeItem(TOKEN_KEY); window.dispatchEvent(new Event(LOGIN_EVENT)) },
  onChange: (changed: () => void) => {
    window.addEventListener(LOGIN_EVENT, changed)
    return () => window.removeEventListener(LOGIN_EVENT, changed)
  },
}

// --- Types ---
export interface Device {
  device_id: string
  name: string
  os_name: string
  os_version: string
  arch: string
  ip_address: string
  status: 'online' | 'offline' | 'busy'
  cpu_cores: number
  ram_total_mb: number
  has_gpu: boolean
  gpu_name?: string
  disk_free_gb: number
  capabilities: string[]
  last_heartbeat: string
  ws_connected: boolean
}

export interface DeviceMetrics {
  cpu_percent: number
  ram_used_mb: number
  gpu_util_percent?: number
  disk_free_gb: number
  active_workloads: number
}

export interface Task {
  task_id: string
  session_id: string
  title: string
  description?: string
  assigned_device_id?: string
  status: string
  priority: number
  project_path?: string
  command?: string
  result?: Record<string, unknown>
  error?: string
  created_at: string
  updated_at: string
  completed_at?: string
}

export interface Approval {
  approval_id: string
  task_id: string
  device_id: string
  action_type: string
  tool_name?: string
  risk_level?: string
  description: string
  payload: Record<string, unknown>
  diff?: string | null
  status: string
  created_at: string
  expires_in_seconds: number // counted by the hub, so a wrong clock here does not matter
}

export interface Fact {
  key: string
  value: string
  category: string
  updated_at: string
}

export interface OllamaStatus {
  online: boolean
  url: string
  active_model: string
  available_models: string[]
  error?: string
}

// --- REST API calls ---
async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${hubToken.get()}` },
  })
  if (resp.ok) return resp.json()
  if (resp.status === 401 && hubToken.get()) hubToken.clear() // expired: ask to log in again
  let detail = `${resp.status} ${resp.statusText}`
  try {
    const body = await resp.json()
    if (typeof body.detail === 'string') detail = body.detail
  } catch { /* not JSON */ }
  throw new Error(detail)
}

const apiGet = <T>(path: string) => request<T>(path)
const apiPost = <T>(path: string, body: unknown) => request<T>(path, { method: 'POST', body: JSON.stringify(body) })

export const api = {
  login: async (clusterSecret: string) => {
    const { token } = await apiPost<{ token: string }>('/api/auth/client-token', { cluster_secret: clusterSecret })
    hubToken.set(token)
  },
  health: () => apiGet<{ status: string; version: string }>('/health'),
  
  // Devices
  listDevices: () => apiGet<Device[]>('/api/devices'),
  getDevice: (id: string) => apiGet<Device>(`/api/devices/${id}`),

  // Tasks
  listTasks: () => apiGet<Task[]>('/api/tasks'),
  getTask: (id: string) => apiGet<Task>(`/api/tasks/${id}`),
  createTask: (payload: {
    title: string
    description?: string
    target_device_id?: string
    required_capabilities?: string[]
    requires_gpu?: boolean
    project_path?: string
    command?: string
  }) => apiPost<Task>('/api/tasks', payload),
  cancelTask: (id: string) => apiPost<{ success: boolean }>(`/api/tasks/${id}/cancel`, {}),

  // Approvals
  listPendingApprovals: () => apiGet<Approval[]>('/api/approvals/pending'),
  resolveApproval: (id: string, approved: boolean, pin?: string) =>
    apiPost<{ success: boolean }>(`/api/approvals/${id}/resolve`, { approved, pin }),

  // Memory
  listFacts: () => apiGet<Fact[]>('/api/memory/facts'),
  saveFact: (key: string, value: string, category?: string) =>
    apiPost<{ success: boolean }>('/api/memory/facts', { key, value, category: category || 'general' }),
  searchFacts: (q: string) => apiGet<Fact[]>(`/api/memory/facts/search?q=${encodeURIComponent(q)}`),

  // Chat
  chat: (message: string, conversationId?: string) =>
    apiPost<{ reply: string; model: string }>('/api/chat', { message, conversation_id: conversationId }),

  // Models
  ollamaStatus: () => apiGet<OllamaStatus>('/api/models/status'),
  selectModel: (model: string) => apiPost<{ success: boolean; active_model: string }>('/api/models/select', { model }),
}

// --- WebSocket Client ---
export type WSMessage =
  | { type: 'snapshot'; devices: Device[]; tasks: Task[]; pending_approvals: Approval[] }
  | { type: 'device.status_changed'; device_id: string; status: string }
  | { type: 'device.telemetry'; device_id: string; metrics: DeviceMetrics }
  | { type: 'task.created'; task: Task }
  | { type: 'task.dispatched'; task_id: string; device_id: string; reasoning: string }
  | { type: 'task.output_stream'; task_id: string; stream: string; content: string; device_id: string }
  | { type: 'task.completed'; task_id: string; status: string; result: unknown }
  | { type: 'task.failed'; task_id: string; status: string; error: string }
  | { type: 'approval.challenge'; approval_id: string; task_id: string; description: string; diff?: string }
  | { type: 'approval.resolved'; approval_id: string; approved: boolean }

export function createClientWebSocket(onMessage: (msg: WSMessage) => void): () => void {
  let ws: WebSocket | null = null
  let retryTimeout: ReturnType<typeof setTimeout> | null = null
  let stopped = false

  function connect() {
    ws = new WebSocket(`${WS_BASE}/ws/client?token=${encodeURIComponent(hubToken.get())}`)
    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data) as WSMessage
        onMessage(msg)
      } catch {
        // ignore parse errors
      }
    }
    ws.onclose = () => {
      if (!stopped) {
        retryTimeout = setTimeout(connect, 3000)
      }
    }
    ws.onerror = () => ws?.close()
  }

  connect()

  return () => {
    stopped = true
    if (retryTimeout) clearTimeout(retryTimeout)
    ws?.close()
  }
}
