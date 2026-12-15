"""VietBuddha visual and semantic alignment experiments."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Resolve this once, before any notebook or CLI stage opens an input.
ROOT = Path(os.environ.get("VIETBUDDHA_WORKSPACE") or REPO).expanduser().resolve()
