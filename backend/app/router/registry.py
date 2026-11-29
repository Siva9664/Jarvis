"""
Live Device Connection Registry and WebSocket Manager.
Tracks active WebSocket connections from Device Agents, Web Dashboard, and Android app.
"""

import asyncio
import json
from typing import Dict, Set, Optional, Any
from fastapi import WebSocket
from backend.app.db.models import DBManager

class ConnectionManager:
    def __init__(self):
        # device_id -> WebSocket connection
        self.active_agents: Dict[str, WebSocket] = {}
        # Set of active dashboard/mobile client WebSockets
        self.active_clients: Set[WebSocket] = set()
        self.db = DBManager()

    async def register_agent_socket(self, device_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active_agents[device_id] = websocket
        # Notify dashboard clients that device is online
        await self.broadcast_to_clients({
            "type": "device.status_changed",
            "device_id": device_id,
            "status": "online",
        })

    def unregister_agent_socket(self, device_id: str):
        if device_id in self.active_agents:
            del self.active_agents[device_id]

    async def register_client_socket(self, websocket: WebSocket):
        await websocket.accept()
        self.active_clients.add(websocket)

    def unregister_client_socket(self, websocket: WebSocket):
        self.active_clients.discard(websocket)

    async def send_to_agent(self, device_id: str, message: Dict[str, Any]) -> bool:
        """Sends a task or command payload to a specific connected agent."""
        ws = self.active_agents.get(device_id)
        if not ws:
            return False
        try:
            await ws.send_text(json.dumps(message))
            return True
        except Exception:
            self.unregister_agent_socket(device_id)
            return False

    async def broadcast_to_clients(self, message: Dict[str, Any]):
        """Broadcasts event (e.g. log stream, approval challenge, status change) to all dashboards/mobiles."""
        payload = json.dumps(message)
        stale = set()
        for client in self.active_clients:
            try:
                await client.send_text(payload)
            except Exception:
                stale.add(client)
        for dead in stale:
            self.active_clients.discard(dead)

    def is_agent_connected(self, device_id: str) -> bool:
        return device_id in self.active_agents

_connection_manager = None

def get_connection_manager() -> ConnectionManager:
    global _connection_manager
    if _connection_manager is None:
        _connection_manager = ConnectionManager()
    return _connection_manager
