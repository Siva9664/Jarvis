import { useState, useEffect, useCallback, useRef } from 'react'
import {
  api, createClientWebSocket,
  Device, Task, Approval, Fact, DeviceMetrics, OllamaStatus, WSMessage
} from '../services/api'

export interface JarvisStore {
  // State
  devices: Device[]
  tasks: Task[]
  pendingApprovals: Approval[]
  facts: Fact[]
  deviceMetrics: Record<string, DeviceMetrics>
  ollamaStatus: OllamaStatus | null
  wsConnected: boolean
  taskLogs: Record<string, string>

  // Actions
  refreshDevices: () => void
  refreshTasks: () => void
  refreshApprovals: () => void
  refreshFacts: () => void
  refreshOllama: () => void
  createTask: (payload: Parameters<typeof api.createTask>[0]) => Promise<Task>
  cancelTask: (id: string) => Promise<Task>
  resolveApproval: (id: string, approved: boolean) => Promise<void>
  saveFact: (key: string, value: string, category?: string) => Promise<void>
  chat: (message: string) => Promise<string>
}

export function useJarvisStore(): JarvisStore {
  const [devices, setDevices] = useState<Device[]>([])
  const [tasks, setTasks] = useState<Task[]>([])
  const [pendingApprovals, setPendingApprovals] = useState<Approval[]>([])
  const [facts, setFacts] = useState<Fact[]>([])
  const [deviceMetrics, setDeviceMetrics] = useState<Record<string, DeviceMetrics>>({})
  const [ollamaStatus, setOllamaStatus] = useState<OllamaStatus | null>(null)
  const [wsConnected, setWsConnected] = useState(false)
  const [taskLogs, setTaskLogs] = useState<Record<string, string>>({})
  const wsCleanupRef = useRef<(() => void) | null>(null)

  // Initial data load
  useEffect(() => {
    refreshDevices()
    refreshTasks()
    refreshApprovals()
    refreshFacts()
    refreshOllama()
  }, [])

  // WebSocket live updates
  useEffect(() => {
    const cleanup = createClientWebSocket((msg: WSMessage) => {
      switch (msg.type) {
        case 'snapshot':
          setDevices(msg.devices)
          setTasks(msg.tasks)
          setPendingApprovals(msg.pending_approvals)
          break
        case 'device.status_changed':
          setDevices(prev => prev.map(d =>
            d.device_id === msg.device_id ? { ...d, status: msg.status as Device['status'], ws_connected: msg.status === 'online' } : d
          ))
          break
        case 'device.telemetry':
          setDeviceMetrics(prev => ({ ...prev, [msg.device_id]: msg.metrics }))
          break
        case 'task.created':
          setTasks(prev => [msg.task, ...prev.filter(t => t.task_id !== msg.task.task_id)])
          break
        case 'task.updated':
          if (msg.task) setTasks(prev => prev.map(t => (t.task_id === msg.task.task_id ? msg.task : t)))
          break
        case 'task.output_stream':
          setTaskLogs(prev => ({
            ...prev,
            [msg.task_id]: (prev[msg.task_id] || '') + msg.content
          }))
          break
        case 'task.completed':
        case 'task.failed':
          setTasks(prev => prev.map(t =>
            t.task_id === msg.task_id ? { ...t, status: msg.status } : t
          ))
          break
        case 'approval.challenge':
          refreshApprovals()
          break
        case 'approval.resolved':
          setPendingApprovals(prev => prev.filter(a => a.approval_id !== msg.approval_id))
          break
      }
    }, setWsConnected)
    wsCleanupRef.current = cleanup
    return () => {
      setWsConnected(false)
      cleanup()
    }
  }, [])

  const refreshDevices = useCallback(() => {
    api.listDevices().then(setDevices).catch(() => {})
  }, [])

  const refreshTasks = useCallback(() => {
    api.listTasks().then(setTasks).catch(() => {})
  }, [])

  const refreshApprovals = useCallback(() => {
    api.listPendingApprovals().then(setPendingApprovals).catch(() => {})
  }, [])

  const refreshFacts = useCallback(() => {
    api.listFacts().then(setFacts).catch(() => {})
  }, [])

  const refreshOllama = useCallback(() => {
    api.ollamaStatus().then(setOllamaStatus).catch(() => {})
  }, [])

  const createTask = useCallback(async (payload: Parameters<typeof api.createTask>[0]) => {
    const task = await api.createTask(payload)
    setTasks(prev => [task, ...prev.filter(t => t.task_id !== task.task_id)])
    return task
  }, [])

  const cancelTask = useCallback(async (id: string) => {
    // No optimistic "Stopped": show what the hub reports (Stopping… until the device confirms).
    const task = await api.cancelTask(id)
    setTasks(prev => prev.map(t => (t.task_id === id ? task : t)))
    return task
  }, [])

  const resolveApproval = useCallback(async (id: string, approved: boolean) => {
    await api.resolveApproval(id, approved)
    setPendingApprovals(prev => prev.filter(a => a.approval_id !== id))
  }, [])

  const saveFact = useCallback(async (key: string, value: string, category?: string) => {
    await api.saveFact(key, value, category)
    refreshFacts()
  }, [refreshFacts])

  const chat = useCallback(async (message: string) => {
    const resp = await api.chat(message)
    return resp.reply
  }, [])

  return {
    devices, tasks, pendingApprovals, facts, deviceMetrics,
    ollamaStatus, wsConnected, taskLogs,
    refreshDevices, refreshTasks, refreshApprovals, refreshFacts, refreshOllama,
    createTask, cancelTask, resolveApproval, saveFact, chat,
  }
}
