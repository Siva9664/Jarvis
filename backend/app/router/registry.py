"""
Live connection registry for device agents and owner clients (dashboard / phone).
"""

import asyncio
import json
import logging
from typing import Any, Dict, Optional, Set

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self):
        # device_id -> WebSocket connection
        self.active_agents: Dict[str, WebSocket] = {}
        self.active_clients: Set[WebSocket] = set()
        # Set by /api/tasks/emergency-stop; new tasks are refused while True.
        self.emergency_stopped = False
        self._answers: Dict[str, asyncio.Future] = {}  # approval id -> the device's reply to the owner's answer

    async def answer_approval(self, device_id: str, response: Dict[str, Any], timeout: float) -> Optional[Dict[str, Any]]:
        """Send the owner's signed answer and wait for what the device says. None: no reply."""
        approval_id = response["approval_id"]
        waiting = self._answers[approval_id] = asyncio.get_running_loop().create_future()
        try:
            if not await self.send_to_agent(device_id, {"type": "approval.answer", "response": response}):
                return None
            return await asyncio.wait_for(waiting, timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            self._answers.pop(approval_id, None)

    def approval_result(self, approval_id: str, result: Dict[str, Any]) -> None:
        waiting = self._answers.get(approval_id)
        if waiting is not None and not waiting.done():
            waiting.set_result(result)

    async def register_agent_socket(self, device_id: str, websocket: WebSocket):
        await websocket.accept()
        previous = self.active_agents.get(device_id)
        self.active_agents[device_id] = websocket
        if previous is not None and previous is not websocket:
            # A reconnect replaces the old socket; close it so it cannot keep sending.
            try:
                await previous.close(code=4000)
            except Exception:
                pass
        await self.broadcast_to_clients({"type": "device.status_changed", "device_id": device_id, "status": "online"})
        if self.emergency_stopped:
            await self.send_to_agent(device_id, {"type": "agent.emergency_stop"})

    def unregister_agent_socket(self, device_id: str, websocket: WebSocket = None) -> bool:
        """Remove the agent's socket. With `websocket`, only if it is still the current one.

        Returns True if a socket was removed. This stops a stale socket's
        disconnect handler from dropping the device's newer connection.
        """
        current = self.active_agents.get(device_id)
        if current is None or (websocket is not None and current is not websocket):
            return False
        del self.active_agents[device_id]
        return True

    async def disconnect_agent(self, device_id: str, reason: str = "") -> None:
        ws = self.active_agents.pop(device_id, None)
        if ws is not None:
            try:
                await ws.close(code=1008, reason=reason[:120])
            except Exception:
                pass

    async def register_client_socket(self, websocket: WebSocket):
        await websocket.accept()
        self.active_clients.add(websocket)

    def unregister_client_socket(self, websocket: WebSocket):
        self.active_clients.discard(websocket)

    async def send_to_agent(self, device_id: str, message: Dict[str, Any]) -> bool:
        ws = self.active_agents.get(device_id)
        if not ws:
            return False
        try:
            await ws.send_text(json.dumps(message))
            return True
        except Exception:
            self.unregister_agent_socket(device_id, ws)
            return False

    async def broadcast_to_agents(self, message: Dict[str, Any]) -> int:
        sent = 0
        for device_id in list(self.active_agents):
            if await self.send_to_agent(device_id, message):
                sent += 1
        return sent

    async def broadcast_to_clients(self, message: Dict[str, Any]):
        payload = json.dumps(message)
        stale = set()
        for client in list(self.active_clients):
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
