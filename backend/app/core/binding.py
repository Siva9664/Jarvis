"""Where the hub may listen: this computer itself, or its Tailscale address. Nothing else without --unsafe-bind.

The hub speaks plain HTTP and takes the cluster secret and the PIN, so it must not be reachable from a shared network.
`check_bind` stops a wrong start. `BindGuard` also covers a start that bypasses it (`uvicorn ... --host 0.0.0.0`): it
refuses every connection that arrived on another address.
"""

from __future__ import annotations

import ipaddress
import logging
import time
from typing import Dict, List, Optional, Union

import psutil

logger = logging.getLogger("jarvis.hub")
Address = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]

_TAILNET = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
# The range alone is no proof: mobile providers give out 100.64.0.0/10 addresses too.
_INTERFACES = ("tailscale", "utun")  # Linux and Windows, macOS


class BindError(RuntimeError):
    """The hub must not listen there."""


def _address(text: str) -> Optional[Address]:
    try:
        found = ipaddress.ip_address(text.strip("[]").split("%")[0])
    except ValueError:
        return None
    return getattr(found, "ipv4_mapped", None) or found


def tailscale_addresses() -> List[str]:
    """Addresses on this computer's Tailscale interface, IPv4 first."""
    found = [a for name, entries in psutil.net_if_addrs().items() if name.lower().startswith(_INTERFACES)
             for a in (_address(e.address) for e in entries) if a is not None
             and any(a.version == net.version and a in net for net in _TAILNET)]
    return [str(a) for a in sorted(found, key=lambda a: a.version)]


def allowed(address: Address) -> bool:
    return address.is_loopback or str(address) in tailscale_addresses()


def check_bind(host: str, unsafe: bool = False) -> str:
    """The address to listen on. `tailscale` stands for this computer's Tailscale address. Raises BindError."""
    host = host.strip()
    if host.lower() == "tailscale":
        found = tailscale_addresses()
        if not found:
            raise BindError("JARVIS_HOST=tailscale, but this computer has no Tailscale address. Is Tailscale running?")
        return found[0]
    address = _address("127.0.0.1" if host.lower() == "localhost" else host)
    if address is not None and allowed(address):
        return str(address)
    if unsafe:
        logger.warning("UNSAFE BIND: the hub listens on %s, outside this computer and Tailscale. Anyone on that network "
                       "can reach it, and the cluster secret and PIN are sent without encryption.", host)
        return host
    raise BindError(f"Refusing to listen on {host!r}. Use 127.0.0.1, or JARVIS_HOST=tailscale for this computer's "
                    "Tailscale address. To expose the hub to other networks anyway, start it with --unsafe-bind.")


class BindGuard:
    """ASGI middleware: only connections that came in on an allowed address are served."""

    def __init__(self, app):
        self.app = app
        self.unsafe = False  # set by `run` after --unsafe-bind
        self._known: Dict[str, float] = {}  # local address -> allowed until

    def _refused(self, scope) -> Optional[str]:
        server = scope.get("server")
        address = _address(str(server[0])) if server else None
        if self.unsafe or address is None:  # None: a unix socket or the test client, not a network address
            return None
        key = str(address)
        if self._known.get(key, 0) > time.monotonic():
            return None
        if not allowed(address):
            return key
        self._known[key] = time.monotonic() + 60  # Tailscale can stop and give the address up
        return None

    async def __call__(self, scope, receive, send):
        refused = self._refused(scope) if scope["type"] in ("http", "websocket") else None
        if refused is None:
            return await self.app(scope, receive, send)
        logger.warning("refused a connection on %s: the hub may only be reached on this computer or over Tailscale",
                       refused)
        if scope["type"] == "websocket":
            await receive()
            return await send({"type": "websocket.close", "code": 1008})
        await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body",
                    "body": b'{"detail":"The hub may only be reached on its own computer or over Tailscale."}'})
