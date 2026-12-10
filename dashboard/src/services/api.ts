// JARVIS Dashboard — API Service & WebSocket Client
// Communicates with the Central Brain FastAPI backend.

// Same origin by default: the Vite dev server proxies /api, /auth and /ws to the hub,
// and in production the hub serves this build itself (behind `tailscale serve`).
const API_BASE = import.meta.env.VITE_API_BASE || ''

function wsBase(): string {
  if (import.meta.env.VITE_WS_BASE) return import.meta.env.VITE_WS_BASE
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${scheme}://${window.location.host}`
}

// --- Session state (memory only) ---
// The session itself is an HttpOnly cookie the page cannot read. The CSRF token
// is kept in this module variable only: never in localStorage/sessionStorage/URL.
let csrfToken: string | null = null
let onUnauthorized: (() => void) | null = null

export function setUnauthorizedHandler(handler: (() => void) | null) {
  onUnauthorized = handler
}

export class UnauthorizedError extends Error {}

export interface SessionInfo {
  username: string
  csrf_token: string
  expires_at: number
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
  // Per-task stop (see services/taskStatus.ts for how these are shown)
  cancel_requested_at?: string | null
  cancel_outcome?: string | null
  cancel_detail?: string | null
}

export interface Approval {
  approval_id: string
  task_id: string
  device_id: string
  action_type: string
  description: string
  payload: Record<string, unknown>
  diff?: string
  status: string
  created_at: string
  expires_at: string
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
  const headers: Record<string, string> = { ...(init.headers as Record<string, string>) }
  if (init.method && init.method !== 'GET' && csrfToken) headers['X-CSRF-Token'] = csrfToken
  const resp = await fetch(`${API_BASE}${path}`, { ...init, headers, credentials: 'include', cache: 'no-store' })
  if (resp.status === 401) {
    csrfToken = null
    onUnauthorized?.()
    throw new UnauthorizedError('Signed out')
  }
  if (!resp.ok) throw new Error(`API error ${resp.status}: ${path}`)
  return resp.json()
}

async function apiGet<T>(path: string): Promise<T> {
  return request<T>(path)
}

async function apiPost<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export const auth = {
  /** Current session, or null when signed out. Never triggers the unauthorized handler. */
  async session(): Promise<SessionInfo | null> {
    const resp = await fetch(`${API_BASE}/auth/session`, { credentials: 'include', cache: 'no-store' })
    if (resp.status === 401) {
      csrfToken = null
      return null
    }
    if (!resp.ok) throw new Error(`API error ${resp.status}: /auth/session`)
    const info = (await resp.json()) as SessionInfo
    csrfToken = info.csrf_token
    return info
  },

  /** Throws Error with a user-facing message on failure. */
  async login(username: string, password: string): Promise<SessionInfo> {
    const resp = await fetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      credentials: 'include',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    })
    if (resp.status === 401) throw new Error('Invalid username or password.')
    if (resp.status === 429) throw new Error('Too many failed attempts. Try again later.')
    if (!resp.ok) throw new Error(`Sign-in failed (${resp.status}).`)
    const info = (await resp.json()) as SessionInfo
    csrfToken = info.csrf_token
    return info
  },

  async logout(): Promise<void> {
    try {
      await fetch(`${API_BASE}/auth/logout`, {
        method: 'POST',
        credentials: 'include',
        cache: 'no-store',
        headers: csrfToken ? { 'X-CSRF-Token': csrfToken } : {},
      })
    } finally {
      csrfToken = null
    }
  },
}

export const api = {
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
  /** Request a stop. Returns the task: CANCELLING until the device confirms. */
  cancelTask: (id: string) => apiPost<Task>(`/api/tasks/${id}/cancel`, {}),

  // Approvals
  listPendingApprovals: () => apiGet<Approval[]>('/api/approvals/pending'),
  resolveApproval: (id: string, approved: boolean, reason?: string) =>
    apiPost<{ success: boolean }>(`/api/approvals/${id}/resolve`, { approval_id: id, approved, reason }),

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
  | { type: 'task.updated'; task: Task }
  | { type: 'task.dispatched'; task_id: string; device_id: string; reasoning: string }
  | { type: 'task.output_stream'; task_id: string; stream: string; content: string; device_id: string }
  | { type: 'task.completed'; task_id: string; status: string; result: unknown }
  | { type: 'task.failed'; task_id: string; status: string; error: string }
  | { type: 'approval.challenge'; approval_id: string; task_id: string; description: string; diff?: string }
  | { type: 'approval.resolved'; approval_id: string; approved: boolean }

// Close code the hub uses when the owner session ended (logout or expiry).
const WS_SESSION_ENDED = 4401
const WS_MAX_BACKOFF_MS = 30000

/**
 * Live dashboard socket. Authenticated by the session cookie (sent by the browser
 * on the handshake); the hub also checks the page's Origin.
 * Reconnects with capped exponential backoff while the session is still valid,
 * and stops for good once the hub says the session ended.
 */
export function createClientWebSocket(
  onMessage: (msg: WSMessage) => void,
  onStatus?: (connected: boolean) => void,
): () => void {
  let ws: WebSocket | null = null
  let retryTimeout: ReturnType<typeof setTimeout> | null = null
  let stopped = false
  let attempt = 0

  function stop() {
    stopped = true
    if (retryTimeout) clearTimeout(retryTimeout)
    ws?.close()
  }

  async function scheduleReconnect() {
    if (stopped) return
    // A failed handshake looks the same as a network error to the browser, so
    // ask the hub whether we are still signed in before trying again.
    try {
      const session = await auth.session()
      if (!session) {
        stop()
        onUnauthorized?.()
        return
      }
    } catch {
      // Hub unreachable: keep backing off.
    }
    if (stopped) return
    const delay = Math.min(WS_MAX_BACKOFF_MS, 1000 * 2 ** attempt) * (0.5 + Math.random() / 2)
    attempt += 1
    retryTimeout = setTimeout(connect, delay)
  }

  function connect() {
    if (stopped) return
    ws = new WebSocket(`${wsBase()}/ws/client`)
    ws.onopen = () => {
      attempt = 0
      onStatus?.(true)
    }
    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data) as WSMessage
        onMessage(msg)
      } catch {
        // ignore parse errors
      }
    }
    ws.onclose = (event) => {
      onStatus?.(false)
      if (stopped) return
      if (event.code === WS_SESSION_ENDED) {
        stop()
        csrfToken = null
        onUnauthorized?.()
        return
      }
      void scheduleReconnect()
    }
    ws.onerror = () => ws?.close()
  }

  connect()
  return stop
}
