"""The hub's own signing key: devices check that an approval really came from the hub they registered with."""

from functools import lru_cache
from pathlib import Path

from backend.app.core.config import get_config
from security.identity import DeviceIdentity


@lru_cache(maxsize=4)
def _load(key_dir: Path) -> DeviceIdentity:
    return DeviceIdentity.load_or_create(key_dir, "hub")


def hub_identity() -> DeviceIdentity:
    return _load(get_config().data_dir / "keys")
