// src/pages/Devices.tsx
import React, { useEffect } from 'react'
import { useJarvisStore } from '../hooks/useJarvisStore'
import DeviceCard from '../components/DeviceCard'

export default function Devices() {
  const { devices, refreshDevices, wsConnected, deviceMetrics } = useJarvisStore()

  useEffect(() => {
    refreshDevices()
  }, [refreshDevices])

  return (
    <div className="p-6">
      <header className="flex items-center justify-between mb-4">
        <h1 className="text-2xl font-bold">Devices</h1>
        <span className={`text-sm ${wsConnected ? 'text-emerald-400' : 'text-gray-500'}`}>WebSocket {wsConnected ? 'Connected' : 'Disconnected'}</span>
      </header>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {devices.map(d => (
          <DeviceCard key={d.device_id} device={d} metrics={deviceMetrics[d.device_id]} />
        ))}
      </div>
    </div>
  )
}
