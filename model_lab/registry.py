"""The model registry lives in `intelligence.registry` so every device can read it; re-exported here."""

from intelligence.registry import GATE_METRIC, ModelEntry, ModelRegistry, RegistryError

__all__ = ["GATE_METRIC", "ModelEntry", "ModelRegistry", "RegistryError"]
