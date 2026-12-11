"""Shared data path configuration.

All analysis scripts resolve data directories through DATA_DIR so that switching
to a different storage location (e.g. university server) requires only setting one
environment variable rather than touching any analysis code.

Usage in analysis scripts::

    from src.common.paths import DATA_DIR

    self.trades_dir = Path(trades_dir or DATA_DIR / "polymarket" / "trades")

To point at a different data root, set DATA_DIR in your .env file or shell::

    DATA_DIR=/mnt/university-storage/polymarket-data
"""

import os
from pathlib import Path

# Repo root is three levels above this file (src/common/paths.py → src/common → src → repo root)
_REPO_ROOT = Path(__file__).parent.parent.parent

# Override with DATA_DIR environment variable to point at university or remote storage.
# Defaults to <repo_root>/data — works out of the box after `make setup`.
DATA_DIR = Path(os.getenv("DATA_DIR", _REPO_ROOT / "data"))
