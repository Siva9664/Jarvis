import React from 'react'
import { Monitor, Wifi, WifiOff, Cpu, MemoryStick, HardDrive, Zap } from 'lucide-react'
import type { Device, DeviceMetrics } from '../services/api'

interface DeviceCardProps {
  device: Device
  metrics?: DeviceMetrics
  onClick?: () => void
}

function StatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    online: 'bg-emerald-500/20 text-emerald-400 border-emerald-500/40',
    offline: 'bg-gray-700/40 text-gray-400 border-gray-600/40',
    busy: 'bg-amber-500/20 text-amber-400 border-amber-500/40',
  }
  const dots: Record<string, string> = {
    online: 'bg-emerald-400 animate-pulse',
    offline: 'bg-gray-500',
    busy: 'bg-amber-400 animate-pulse',
  }
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${styles[status] || styles.offline}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${dots[status] || dots.offline}`} />
      {status.toUpperCase()}
    </span>
  )
}

function MetricBar({ label, value, max, unit, color }: {
  label: string; value: number; max: number; unit: string; color: string
}) {
  const pct = Math.min(100, (value / max) * 100)
  return (
    <div>
      <div className="flex justify-between text-xs text-gray-400 mb-1">
        <span>{label}</span>
        <span>{value.toFixed(0)}{unit} / {max.toFixed(0)}{unit}</span>
      </div>
      <div className="h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-500 ${color}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  )
}

export default function DeviceCard({ device, metrics, onClick }: DeviceCardProps) {
  const isOnline = device.status === 'online'

  return (
    <div
      className="card hover:border-gray-600 transition-all cursor-pointer group"
      onClick={onClick}
    >
      <div className="flex items-start justify-between mb-3">
        <div className="flex items-center gap-2">
          <div className={`p-2 rounded-lg ${isOnline ? 'bg-cyan-500/10' : 'bg-gray-800'}`}>
            <Monitor className={`w-4 h-4 ${isOnline ? 'text-cyan-400' : 'text-gray-500'}`} />
          </div>
          <div>
            <h3 className="font-semibold text-sm text-gray-100 group-hover:text-cyan-400 transition-colors">
              {device.name}
            </h3>
            <p className="text-xs text-gray-500">{device.os_name} {device.os_version} · {device.arch}</p>
          </div>
        </div>
        <StatusBadge status={device.status} />
      </div>

      {/* Specs row */}
      <div className="flex items-center gap-4 text-xs text-gray-400 mb-3">
        <span className="flex items-center gap-1">
          <Cpu className="w-3 h-3" /> {device.cpu_cores} cores
        </span>
        <span className="flex items-center gap-1">
          <MemoryStick className="w-3 h-3" /> {(device.ram_total_mb / 1024).toFixed(0)} GB
        </span>
        {device.has_gpu && (
          <span className="flex items-center gap-1 text-purple-400">
            <Zap className="w-3 h-3" /> GPU
          </span>
        )}
        <span className="flex items-center gap-1">
          <HardDrive className="w-3 h-3" /> {device.disk_free_gb.toFixed(0)} GB free
        </span>
      </div>

      {/* Work the agent is tracking right now (running or waiting for approval), from its heartbeat. */}
      {metrics && isOnline && (
        <p className="text-xs text-gray-400 mb-1" data-testid="device-workloads">
          Running tasks: <span className="text-gray-200 font-medium">{metrics.active_workloads}</span>
        </p>
      )}

      {/* Live Metrics */}
      {metrics && isOnline && (
        <div className="space-y-2 mt-3 pt-3 border-t border-gray-800">
          <MetricBar
            label="CPU"
            value={metrics.cpu_percent}
            max={100}
            unit="%"
            color="bg-cyan-500"
          />
          <MetricBar
            label="RAM"
            value={metrics.ram_used_mb / 1024}
            max={device.ram_total_mb / 1024}
            unit=" GB"
            color="bg-violet-500"
          />
          {metrics.gpu_util_percent != null && (
            <MetricBar
              label="GPU"
              value={metrics.gpu_util_percent}
              max={100}
              unit="%"
              color="bg-emerald-500"
            />
          )}
        </div>
      )}

      {/* Capabilities */}
      <div className="mt-3 flex flex-wrap gap-1">
        {device.capabilities.slice(0, 4).map(cap => (
          <span key={cap} className="text-xs bg-gray-800 text-gray-400 px-2 py-0.5 rounded">
            {cap.replace(/_/g, ' ')}
          </span>
        ))}
        {device.capabilities.length > 4 && (
          <span className="text-xs text-gray-500">+{device.capabilities.length - 4} more</span>
        )}
      </div>

      {/* Connection indicator */}
      <div className="mt-3 pt-2 border-t border-gray-800 flex items-center gap-1.5 text-xs">
        {device.ws_connected ? (
          <><Wifi className="w-3 h-3 text-emerald-400" /><span className="text-emerald-400">WebSocket connected</span></>
        ) : (
          <><WifiOff className="w-3 h-3 text-gray-500" /><span className="text-gray-500">WebSocket offline</span></>
        )}
        <span className="text-gray-600 ml-auto">{device.ip_address}</span>
      </div>
    </div>
  )
}
