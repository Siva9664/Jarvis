"""
Live Device Connection Registry and WebSocket Manager.
Tracks active WebSocket connections from Device Agents, Web Dashboard, and Android app.
"""

import json
from typing import Any, Callable, Dict, Optional

from fastapi import WebSocket

from backend.app.db.models import DBManager

# Close code sent to a dashboard socket whose owner session ended (logout/expiry).
WS_CLOSE_SESSION_ENDED = 4401


class ConnectionManager:
    def __init__(self):
        # device_id -> WebSocket connection
        self.active_agents: Dict[str, WebSocket] = {}
        # dashboard/mobile client WebSocket -> owner session hash it was opened with
        self.active_clients: Dict[WebSocket, str] = {}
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

    def unregister_agent_socket(self, device_id: str, websocket: Optional[WebSocket] = None):
        """Forget a device's socket. With `websocket`, only if it is still the current one,
        so a stale disconnect cannot unregister the socket of a newer reconnect."""
        current = self.active_agents.get(device_id)
        if current is not None and (websocket is None or current is websocket):
            del self.active_agents[device_id]

    def register_client_socket(self, websocket: WebSocket, session_hash: str):
        """Track an already-accepted, authenticated client socket."""
        self.active_clients[websocket] = session_hash

    def unregister_client_socket(self, websocket: WebSocket):
        self.active_clients.pop(websocket, None)

    async def _close_client(self, websocket: WebSocket) -> None:
        self.active_clients.pop(websocket, None)
        try:
            await websocket.close(code=WS_CLOSE_SESSION_ENDED, reason="session ended")
        except Exception:
            pass

    async def close_clients_for_session(self, session_hash: str) -> int:
        targets = [ws for ws, h in list(self.active_clients.items()) if h == session_hash]
        for ws in targets:
            await self._close_client(ws)
        return len(targets)

    async def close_invalid_client_sessions(self, is_valid: Callable[[str], bool]) -> int:
        """Close every client socket whose session is no longer valid (expired or revoked)."""
        targets = [ws for ws, h in list(self.active_clients.items()) if not is_valid(h)]
        for ws in targets:
            await self._close_client(ws)
        return len(targets)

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
        # Never send an event over a socket whose owner session has ended, even
        # between watchdog sweeps.
        from backend.app.core.owner_auth import session_is_valid

        await self.close_invalid_client_sessions(session_is_valid)
        stale = []
        for client in list(self.active_clients):
            try:
                await client.send_text(payload)
            except Exception:
                stale.append(client)
        for dead in stale:
            self.active_clients.pop(dead, None)

    def is_agent_connected(self, device_id: str) -> bool:
        return device_id in self.active_agents

_connection_manager = None

def get_connection_manager() -> ConnectionManager:
    global _connection_manager
    if _connection_manager is None:
        _connection_manager = ConnectionManager()
    return _connection_manager
