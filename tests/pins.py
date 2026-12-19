"""Looks for a PIN in logs that also contain times and hashes."""

import json
import re
from typing import Any


def shows_pin(found: Any, pin: str) -> bool:
    """Whether the PIN is anywhere in it on its own. The same digits inside a longer number or a hash, such as the time
    1797682468, are a coincidence."""
    return re.search(rf"(?<![0-9a-f]){re.escape(pin)}(?![0-9a-f])", json.dumps(found, default=str)) is not None
