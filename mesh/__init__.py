"""Peer-to-peer JARVIS mesh: discovery, pairing, encrypted links, delegation.

No server is required. Every node owns its identity (`security.identity`),
its trust store (`security.trust`) and its own executor and model. The hub,
when present, is just another optional client.
"""

from mesh.discovery import DiscoveredPeer, Discovery
from mesh.node import MeshError, PeerNode, PeerUnavailable
from security.approvals import sign_approval

__all__ = ["DiscoveredPeer", "Discovery", "MeshError", "PeerNode", "PeerUnavailable", "sign_approval"]
