"""The reproduction profile (configs/reproduction.json): recipes, recovered semantics, assumptions, gates."""
from __future__ import annotations

import json

from ...config import PACKAGE_ROOT

PROFILE = PACKAGE_ROOT / 'configs' / 'reproduction.json'

KEY = ['county', 'issue', 'lead_minutes']

def profile() -> dict:
    return json.loads(PROFILE.read_text())
